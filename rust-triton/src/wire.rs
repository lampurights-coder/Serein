//! ModelInfer subset of NVIDIA's inference.GRPCInferenceService.
//! Only raw UINT8 vectors are accepted. The channels never carry a pickle or paths.
use bytes::Bytes;
use prost::Message;
use serde_json::Value;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;
use tonic::{
    Request,
    client::Grpc,
    transport::{Channel, Endpoint},
};
use tonic_prost::ProstCodec;

static SEQ: AtomicU64 = AtomicU64::new(1);
pub static STARTUP_PROBES: AtomicU64 = AtomicU64::new(0);
pub static SUCCESS: AtomicU64 = AtomicU64::new(0);
pub static FAILURE: AtomicU64 = AtomicU64::new(0);
pub static MICROS: AtomicU64 = AtomicU64::new(0);
const LIMIT: usize = 64 * 1024 * 1024;

#[derive(Clone, PartialEq, Message)]
struct Tensor {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(string, tag = "2")]
    datatype: String,
    #[prost(int64, repeated, tag = "3")]
    shape: Vec<i64>,
}
impl Tensor {
    fn vector(name: &str, len: usize) -> Self {
        Self {
            name: name.into(),
            datatype: "UINT8".into(),
            shape: vec![len as i64],
        }
    }
}
#[derive(Clone, PartialEq, Message)]
struct InferRequest {
    #[prost(string, tag = "1")]
    model_name: String,
    #[prost(string, tag = "2")]
    model_version: String,
    #[prost(string, tag = "3")]
    id: String,
    #[prost(message, repeated, tag = "5")]
    inputs: Vec<Tensor>,
    #[prost(bytes = "bytes", repeated, tag = "7")]
    data: Vec<Bytes>,
}
#[derive(Clone, PartialEq, Message)]
struct InferResponse {
    #[prost(string, tag = "1")]
    model_name: String,
    #[prost(string, tag = "2")]
    model_version: String,
    #[prost(string, tag = "3")]
    id: String,
    #[prost(message, repeated, tag = "5")]
    outputs: Vec<Tensor>,
    #[prost(bytes = "bytes", repeated, tag = "6")]
    data: Vec<Bytes>,
}

fn parse(res: InferResponse, id: &str) -> Result<(Value, Bytes), String> {
    if res.model_name != "serein"
        || res.model_version != "1"
        || res.id != id
        || res.outputs.len() != 2
        || res.data.len() != 2
    {
        return Err("Mismatched response envelope".into());
    }
    let (mut info, mut bits) = (None, None);
    for (tensor, data) in res.outputs.into_iter().zip(res.data) {
        if tensor.datatype != "UINT8" || tensor.shape != [data.len() as i64] || data.is_empty() {
            return Err("Invalid tensor".into());
        }
        match tensor.name.as_str() {
            "INFO" if info.is_none() && data.len() <= 2 * 1024 * 1024 => {
                info = Some(serde_json::from_slice(&data).map_err(|_| "Invalid metadata")?);
            }
            "BITS" if bits.is_none() => bits = Some(data),
            _ => return Err("Unexpected output".into()),
        }
    }
    Ok((
        info.ok_or("Missing metadata")?,
        bits.ok_or("Missing masks")?,
    ))
}

#[derive(Clone)]
pub struct Triton(Channel);
impl Triton {
    pub fn connect() -> Self {
        let ep = Endpoint::from_static("http://127.0.0.1:18081")
            .connect_timeout(Duration::from_secs(2))
            .tcp_nodelay(true)
            .http2_adaptive_window(true);
        Self(ep.connect_lazy())
    }
    // Polling during engine load is expected. Keep startup probes separate
    // from RPC failures so readiness checks never count as failed inspections.
    pub async fn startup_ready(&self) -> bool {
        STARTUP_PROBES.fetch_add(1, Relaxed);
        let wait = Duration::from_secs(4);
        let probe = self.call(
            serde_json::json!({"op":"metadata"}),
            Bytes::from_static(&[0]),
            wait,
        );
        matches!(tokio::time::timeout(wait, probe).await, Ok(Ok(_)))
    }
    pub async fn infer(
        &self,
        opts: Value,
        pixels: impl Into<Bytes>,
    ) -> Result<(Value, Bytes), String> {
        let t = std::time::Instant::now();
        let wait = Duration::from_secs(if opts["op"] == "metadata" { 4 } else { 30 });
        let r = tokio::time::timeout(wait, self.call(opts, pixels.into(), wait))
            .await
            .unwrap_or_else(|_| Err("Triton timeout".into()));
        // The transport deadline and the outer watchdog can fire together.
        let r = match r {
            Err(_) if t.elapsed() >= wait => Err("Triton timeout".into()),
            result => result,
        };
        MICROS.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        if r.is_ok() { &SUCCESS } else { &FAILURE }.fetch_add(1, Relaxed);
        r
    }
    async fn call(
        &self,
        opts: Value,
        pixels: Bytes,
        timeout: Duration,
    ) -> Result<(Value, Bytes), String> {
        let args = serde_json::to_vec(&opts).map_err(|_| "Bad options")?;
        if pixels.is_empty() || pixels.len() > 2048 * 2048 * 3 || args.len() > 2048 {
            return Err("Bad request size".into());
        }
        let id = SEQ.fetch_add(1, Relaxed).to_string();
        let mut req = Request::new(InferRequest {
            model_name: "serein".into(),
            model_version: "1".into(),
            id: id.clone(),
            inputs: vec![
                Tensor::vector("PIXELS", pixels.len()),
                Tensor::vector("OPTIONS", args.len()),
            ],
            data: vec![pixels, args.into()],
        });
        req.set_timeout(timeout);
        let mut client = Grpc::new(self.0.clone())
            .max_encoding_message_size(LIMIT)
            .max_decoding_message_size(LIMIT);
        client
            .ready()
            .await
            .map_err(|e| format!("Triton unavailable: {e}"))?;
        let path = tonic::codegen::http::uri::PathAndQuery::from_static(
            "/inference.GRPCInferenceService/ModelInfer",
        );
        let res = client
            .unary(req, path, ProstCodec::default())
            .await
            .map_err(|e| format!("Triton: {}", e.code()))?;
        parse(res.into_inner(), &id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> InferResponse {
        InferResponse {
            model_name: "serein".into(),
            model_version: "1".into(),
            id: "1".into(),
            outputs: vec![Tensor::vector("BITS", 1), Tensor::vector("INFO", 2)],
            data: vec![Bytes::from_static(&[0]), Bytes::from_static(b"{}")],
        }
    }
    #[tokio::test]
    async fn unresponsive_peer_times_out() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let server = Triton(
            Endpoint::from_shared(format!("http://{}", listener.local_addr().unwrap()))
                .unwrap()
                .connect_lazy(),
        );
        let pending = tokio::spawn(async move {
            let (_no_reply, _) = listener.accept().await.unwrap();
            std::future::pending::<()>().await;
        });
        let now = std::time::Instant::now();
        let err = server
            .infer(serde_json::json!({"op":"metadata"}), vec![0])
            .await
            .unwrap_err();
        pending.abort();
        assert!(err.contains("timeout") || err.contains("deadline"), "{err}");
        assert!(now.elapsed() >= Duration::from_millis(3900));
        assert!(now.elapsed() < Duration::from_secs(6));
    }
    #[test]
    fn response_order() {
        assert!(parse(sample(), "1").is_ok())
    }
    #[test]
    fn cross_request() {
        assert!(parse(sample(), "2").is_err())
    }
    #[test]
    fn wrong_size() {
        let mut obj = sample();
        obj.outputs[0].shape[0] += 1;
        assert!(parse(obj, "1").is_err())
    }
    #[test]
    fn duplicate() {
        let mut obj = sample();
        obj.outputs[1].name = "BITS".into();
        assert!(parse(obj, "1").is_err())
    }
}
