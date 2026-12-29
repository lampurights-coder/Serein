//! Bound buffered photos and asynchronously serialize access to the inspection adapter.
use axum::{
    body::{Body, HttpBody},
    http::{Method, Response, StatusCode, header},
};
use std::{
    sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
    time::{Duration, Instant},
};
use tokio::sync::{Semaphore, SemaphorePermit};

pub fn is_inspection(method: &Method, path: &str) -> bool {
    // The ASGI bridge unquotes URLs. Encoded POST paths must not bypass admission.
    method == Method::POST
        && (matches!(
            path.trim_end_matches('/'),
            "/car-part" | "/car-damage" | "/merge-car-damage-part" | "/v3/inspections"
        ) || path.contains('%'))
}

pub struct Queue {
    capacity: usize,
    slots: Semaphore,
    worker: Semaphore,
    waiting: AtomicUsize,
    started: AtomicU64,
    wait_micros: AtomicU64,
    rejected: AtomicU64,
    timed_out: AtomicU64,
}

pub struct Ticket<'a> {
    queue: &'a Queue,
    _slot: SemaphorePermit<'a>,
}

pub struct Turn<'a> {
    _ticket: Ticket<'a>,
    _worker: SemaphorePermit<'a>,
    pub wait: Duration,
}

#[derive(Debug, PartialEq)]
pub enum Busy {
    Full,
    Timeout,
    Closed,
}

impl Busy {
    pub async fn reject_upload(self, mut body: Body) -> Response<Body> {
        // Closing HTTP/1 with unread bytes can reset the connection and hide the 429.
        // Discard frames from this length-checked upload without retaining the image.
        let drain = async {
            let mut stream = std::pin::Pin::new(&mut body);
            while let Some(Ok(_)) = std::future::poll_fn(|cx| stream.as_mut().poll_frame(cx)).await
            {
            }
        };
        let _ = tokio::time::timeout(Duration::from_secs(5), drain).await;
        self.response()
    }

    pub fn response(self) -> Response<Body> {
        let (status, message) = match self {
            Self::Full => (
                StatusCode::TOO_MANY_REQUESTS,
                "Inspection queue is full. Try again shortly.",
            ),
            Self::Timeout => (
                StatusCode::SERVICE_UNAVAILABLE,
                "Inspection queue wait timed out.",
            ),
            Self::Closed => (
                StatusCode::SERVICE_UNAVAILABLE,
                "Inspection queue is closed.",
            ),
        };
        let mut response = super::error(status, message);
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
        response
    }
}

impl Queue {
    pub const fn new(capacity: usize) -> Self {
        Self {
            capacity,
            slots: Semaphore::const_new(capacity),
            worker: Semaphore::const_new(1),
            waiting: AtomicUsize::new(0),
            started: AtomicU64::new(0),
            wait_micros: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            timed_out: AtomicU64::new(0),
        }
    }

    pub fn reserve(&self) -> Result<Ticket<'_>, Busy> {
        let slot = self.slots.try_acquire().map_err(|_| {
            self.rejected.fetch_add(1, Relaxed);
            Busy::Full
        })?;
        Ok(Ticket {
            queue: self,
            _slot: slot,
        })
    }

    pub fn metrics(&self) -> String {
        format!(
            "\nserein_inference_queue_capacity {}\n\
             serein_inference_admitted {}\n\
             serein_inference_queue_waiting {}\n\
             serein_inference_active {}\n\
             serein_inference_queue_started_total {}\n\
             serein_inference_queue_wait_seconds_total {}\n\
             serein_inference_queue_rejected_total {}\n\
             serein_inference_queue_timeouts_total {}\n",
            self.capacity,
            self.capacity - self.slots.available_permits(),
            self.waiting.load(Relaxed),
            1 - self.worker.available_permits(),
            self.started.load(Relaxed),
            self.wait_micros.load(Relaxed) as f64 / 1e6,
            self.rejected.load(Relaxed),
            self.timed_out.load(Relaxed),
        )
    }
}

// Also decrement the gauge when a client disconnects mid-wait.
struct Waiting<'a>(&'a AtomicUsize);

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

impl<'a> Ticket<'a> {
    pub async fn wait(self, limit: Duration) -> Result<Turn<'a>, Busy> {
        let queue = self.queue;
        let start = Instant::now();
        queue.waiting.fetch_add(1, Relaxed);
        let _waiting = Waiting(&queue.waiting);
        // Tokio's fair semaphore grants access in the order complete uploads arrive.
        let worker = tokio::time::timeout(limit, queue.worker.acquire())
            .await
            .map_err(|_| {
                queue.timed_out.fetch_add(1, Relaxed);
                Busy::Timeout
            })?
            .map_err(|_| Busy::Closed)?;
        let wait = start.elapsed();
        queue.started.fetch_add(1, Relaxed);
        queue
            .wait_micros
            .fetch_add(wait.as_micros() as u64, Relaxed);
        Ok(Turn {
            _ticket: self,
            _worker: worker,
            wait,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const LIMIT: Duration = Duration::from_secs(2);

    #[test]
    fn only_inspection_posts_and_encoded_posts_enter_the_queue() {
        for path in [
            "/car-part",
            "/car-damage",
            "/merge-car-damage-part",
            "/v3/inspections",
            "/car%2Dpart",
        ] {
            assert!(is_inspection(&Method::POST, path));
            assert!(!is_inspection(&Method::GET, path));
        }
        for path in [
            "/test-image",
            "/health",
            "/metrics",
            "/v3/session",
            "/v3/inspections/id/archive",
        ] {
            assert!(!is_inspection(&Method::POST, path));
        }
    }

    #[tokio::test]
    async fn four_ready_requests_take_turns_in_fifo_order() {
        let queue = Queue::new(4);
        let first = queue.reserve().unwrap().wait(LIMIT).await.unwrap();
        let order = std::cell::RefCell::new(Vec::new());
        let run = async |id| {
            let _turn = queue.reserve().unwrap().wait(LIMIT).await.unwrap();
            order.borrow_mut().push(id);
        };
        tokio::join!(biased; run(2), run(3), run(4), async {
            assert_eq!(queue.waiting.load(Relaxed), 3);
            assert_eq!(queue.reserve().err(), Some(Busy::Full));
            drop(first);
        });
        assert_eq!(order.into_inner(), [2, 3, 4]);
        assert_eq!(queue.slots.available_permits(), 4);
        assert_eq!(queue.started.load(Relaxed), 4);
        assert_eq!(queue.rejected.load(Relaxed), 1);
    }

    #[tokio::test]
    async fn incomplete_upload_does_not_hold_the_worker() {
        let queue = Queue::new(2);
        let upload = queue.reserve().unwrap();
        let ready = queue.reserve().unwrap().wait(LIMIT).await.unwrap();
        drop(upload);
        assert!(queue.reserve().is_ok());
        drop(ready);
        assert_eq!(queue.slots.available_permits(), 2);
    }

    #[tokio::test]
    async fn cancellation_and_timeout_return_capacity_without_dispatching() {
        let queue = Queue::new(2);
        let first = queue.reserve().unwrap().wait(LIMIT).await.unwrap();
        tokio::select! {
            biased;
            _ = queue.reserve().unwrap().wait(LIMIT) => panic!("worker already in use"),
            _ = std::future::ready(()) => {}
        }
        assert_eq!(queue.waiting.load(Relaxed), 0);
        let expired = queue
            .reserve()
            .unwrap()
            .wait(Duration::from_millis(1))
            .await;
        assert_eq!(expired.err(), Some(Busy::Timeout));
        assert_eq!(queue.timed_out.load(Relaxed), 1);
        assert_eq!(queue.waiting.load(Relaxed), 0);
        assert_eq!(queue.started.load(Relaxed), 1);
        drop(first);
        assert!(queue.reserve().unwrap().wait(LIMIT).await.is_ok());
    }

    #[test]
    fn overload_is_retryable() {
        let response = Busy::Full.response();
        assert_eq!(response.status(), 429);
        assert_eq!(response.headers()[header::RETRY_AFTER], "1");
        assert_eq!(Busy::Timeout.response().status(), 503);
    }
}
