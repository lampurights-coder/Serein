//! Bound requests end to end. Rotate the GPU permit at every inference stage.
use axum::{
    body::{Body, HttpBody},
    http::{Method, Response, StatusCode, header},
};
use std::{
    collections::BTreeSet,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};
use tokio::sync::{Notify, Semaphore, SemaphorePermit};

// A request has one ready stage at most. Bias toward earlier stages within
// a burst, but age by arrival number so a continuous stream cannot starve
// an older photo. No user waits for a full group or an unfinished upload.
type Rank = (u64, u64);
struct Schedule {
    busy: bool,
    ready: BTreeSet<Rank>,
}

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
    gpu: Mutex<Schedule>,
    changed: Notify,
    started: AtomicU64,
    turns: AtomicU64,
    wait_micros: AtomicU64,
    rejected: AtomicU64,
    timed_out: AtomicU64,
}

pub struct Ticket<'a> {
    _slot: SemaphorePermit<'a>,
}

pub struct Turn<'a> {
    queue: &'a Queue,
    pub wait: Duration,
}

#[derive(Debug, PartialEq)]
pub enum Busy {
    Full,
    Timeout,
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
            gpu: Mutex::new(Schedule {
                busy: false,
                ready: BTreeSet::new(),
            }),
            changed: Notify::const_new(),
            started: AtomicU64::new(0),
            turns: AtomicU64::new(0),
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
        Ok(Ticket { _slot: slot })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn admitted(&self) -> usize {
        self.capacity - self.slots.available_permits()
    }

    pub fn start(&self) -> u64 {
        self.started.fetch_add(1, Relaxed)
    }

    pub fn metrics(&self) -> String {
        let gpu = self.gpu.lock().unwrap();
        format!(
            "\nserein_inference_queue_capacity {}\n\
             serein_inference_admitted {}\n\
             serein_inference_queue_waiting {}\n\
             serein_inference_active {}\n\
             serein_inference_queue_started_total {}\nserein_inference_gpu_turns_total {}\n\
             serein_inference_queue_wait_seconds_total {}\n\
             serein_inference_queue_rejected_total {}\n\
             serein_inference_queue_timeouts_total {}\n",
            self.capacity,
            self.admitted(),
            gpu.ready.len(),
            u8::from(gpu.busy),
            self.started.load(Relaxed),
            self.turns.load(Relaxed),
            self.wait_micros.load(Relaxed) as f64 / 1e6,
            self.rejected.load(Relaxed),
            self.timed_out.load(Relaxed),
        )
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.queue.gpu.lock().unwrap().busy = false;
        self.queue.changed.notify_waiters();
    }
}

// Dropping a queued future (timeout, cancelled pending RPC) must also
// release its rank, even if it was woken just before cancellation.
struct Waiting<'q>(&'q Queue, Rank);
impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        if self.0.gpu.lock().unwrap().ready.remove(&self.1) {
            self.0.changed.notify_waiters();
        }
    }
}

impl Queue {
    pub async fn stage(&self, arrival: u64, phase: u64, limit: Duration) -> Result<Turn<'_>, Busy> {
        let start = Instant::now();
        let rank = (arrival + phase * self.capacity as u64, arrival);
        assert!(self.gpu.lock().unwrap().ready.insert(rank));
        let _waiting = Waiting(self, rank);
        let acquire = async {
            loop {
                // Register before checking the state to avoid missing a release.
                let changed = self.changed.notified();
                {
                    let mut gpu = self.gpu.lock().unwrap();
                    if !gpu.busy && gpu.ready.first() == Some(&rank) {
                        gpu.ready.pop_first();
                        gpu.busy = true;
                        break;
                    }
                }
                changed.await;
            }
        };
        tokio::time::timeout(limit, acquire).await.map_err(|_| {
            self.timed_out.fetch_add(1, Relaxed);
            Busy::Timeout
        })?;
        let wait = start.elapsed();
        self.turns.fetch_add(1, Relaxed);
        self.wait_micros.fetch_add(wait.as_micros() as u64, Relaxed);
        Ok(Turn { queue: self, wait })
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
    async fn eight_ready_inspections_rotate_every_stage() {
        let queue = Queue::new(8);
        let order = std::cell::RefCell::new(Vec::new());
        let run = async |id| {
            let _ticket = queue.reserve().unwrap();
            let arrival = queue.start();
            for phase in 0..5 {
                let _turn = queue.stage(arrival, phase, LIMIT).await.unwrap();
                order.borrow_mut().push(id);
            }
        };
        let gate = queue.stage(99, 0, LIMIT).await.unwrap();
        tokio::join!(biased; run(1),run(2),run(3),run(4),run(5),run(6),run(7),run(8),async {
            assert_eq!(queue.gpu.lock().unwrap().ready.len(), 8);
            assert_eq!(queue.reserve().err(), Some(Busy::Full));
            drop(gate);
        });
        assert_eq!(order.into_inner(), [1, 2, 3, 4, 5, 6, 7, 8].repeat(5));
        assert_eq!(queue.admitted(), 0);
        assert_eq!(queue.started.load(Relaxed), 8);
        assert_eq!(queue.turns.load(Relaxed), 41);
    }

    #[tokio::test]
    async fn upload_and_postprocessing_keep_capacity_but_release_gpu() {
        let q = Queue::new(2);
        let upload = q.reserve().unwrap();
        let ready = q.reserve().unwrap();
        drop(q.stage(0, 0, LIMIT).await.unwrap());
        assert_eq!(q.reserve().err(), Some(Busy::Full));
        drop(q.stage(0, 0, LIMIT).await.unwrap());
        drop((upload, ready));
        assert_eq!(q.admitted(), 0);
    }

    #[tokio::test]
    async fn cancellation_and_timeout_return_capacity_without_dispatching() {
        let queue = Queue::new(2);
        let first = queue.stage(99, 0, LIMIT).await.unwrap();
        tokio::select! {
            biased;
            _ = queue.stage(99,0,LIMIT) => panic!("worker already in use"),
            _ = std::future::ready(()) => {}
        }
        assert_eq!(queue.gpu.lock().unwrap().ready.len(), 0);
        let expired = queue.stage(3, 0, Duration::from_millis(1)).await;
        assert_eq!(expired.err(), Some(Busy::Timeout));
        assert_eq!(queue.timed_out.load(Relaxed), 1);
        assert_eq!(queue.gpu.lock().unwrap().ready.len(), 0);
        assert_eq!(queue.turns.load(Relaxed), 1);
        drop(first);
        assert!(queue.stage(99, 0, LIMIT).await.is_ok());
    }

    #[tokio::test]
    async fn a_late_preflight_gets_a_turn_without_starving_older_damage() {
        let q = Queue::new(8);
        let active = q.stage(1, 2, LIMIT).await.unwrap();
        let order = std::cell::RefCell::new(Vec::new());
        let run = async |id, phase| {
            let _turn = q.stage(id, phase, LIMIT).await.unwrap();
            order.borrow_mut().push(id);
        };
        tokio::join!(biased;run(0,3),run(2,1),run(30,0),async{drop(active)});
        assert_eq!(order.into_inner(), [2, 0, 30]);
    }

    #[test]
    fn overload_is_retryable() {
        let response = Busy::Full.response();
        assert_eq!(response.status(), 429);
        assert_eq!(response.headers()[header::RETRY_AFTER], "1");
        assert_eq!(Busy::Timeout.response().status(), 503);
    }
}
