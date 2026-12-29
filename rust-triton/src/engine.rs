use crate::{resize, wire::Triton};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use serde_json::{Value, json};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicU64, Ordering::Relaxed},
};

// One clock per upload. This follows the request across Python's worker
// threads and the asynchronous damage task, including on error.
#[pyclass(frozen)]
#[derive(Clone)]
pub struct WaitMeter {
    arrival: u64,
    micros: Arc<AtomicU64>,
}

impl WaitMeter {
    pub fn new(arrival: u64) -> Self {
        Self {
            arrival,
            micros: Arc::default(),
        }
    }
    pub fn ms(&self) -> u64 {
        self.micros.load(Relaxed) / 1000
    }
    async fn infer(&self, client: &Triton, opts: Value, pixels: impl Into<bytes::Bytes>) -> Output {
        let remaining = crate::MAX_QUEUE_WAIT
            .saturating_sub(std::time::Duration::from_micros(self.micros.load(Relaxed)));
        let phase = match opts["op"].as_str() {
            Some("vehicle") => 0,
            Some("orientation") => 1,
            Some("segment" | "sam") => 2,
            Some("damage") => 3,
            Some("yolo") => 4,
            _ => return Err("Unknown GPU stage".into()),
        };
        let turn = crate::INSPECTIONS
            .stage(self.arrival, phase, remaining)
            .await
            .map_err(|_| "GPU queue wait timed out")?;
        self.micros.fetch_add(turn.wait.as_micros() as u64, Relaxed);
        client.infer(opts, pixels).await
    }
}
use tokio::runtime::Handle;

static STATE: OnceLock<(Handle, Triton)> = OnceLock::new();
pub fn init(triton: Triton) {
    assert!(STATE.set((Handle::current(), triton)).is_ok());
}

fn run(meter: &WaitMeter, settings: Value, pixels: Vec<u8>) -> Output {
    let (rt, server) = STATE.get().ok_or("No channel")?;
    rt.block_on(meter.infer(server, settings, pixels))
}
fn input(raw: &[u8], w: usize, h: usize) -> PyResult<()> {
    if w == 0 || h == 0 || w.max(h) > 12000 || w * h > 24_000_000 || raw.len() != w * h * 3 {
        return Err(PyValueError::new_err("Invalid RGB frame"));
    }
    Ok(())
}
#[pyfunction]
fn metadata(py: Python<'_>) -> PyResult<String> {
    py.detach(|| {
        let (rt, server) = STATE.get().ok_or("No channel")?;
        rt.block_on(server.infer(json!({"op":"metadata"}), vec![0]))
    })
    .map(|r| r.0.to_string())
    .map_err(PyRuntimeError::new_err)
}
#[pyfunction]
fn preflight(
    py: Python<'_>,
    data: &[u8],
    w: usize,
    h: usize,
    force: bool,
    rotation: i32,
    meter: &WaitMeter,
) -> PyResult<String> {
    input(data, w, h)?;
    if !matches!(rotation, -1 | 0 | 90 | 180 | 270) {
        return Err(PyValueError::new_err("Rotation"));
    }
    py.detach(|| {
        let now = std::time::Instant::now();
        let mut gate = json!({"status":"bypassed"});
        if !force {
            gate = run(
                meter,
                json!({"op":"vehicle"}),
                resize::prepare(data, w, h, true),
            )?
            .0;
            gate["ms"] = json!(now.elapsed().as_secs_f64() * 1000.);
        }
        let tilt = if rotation == -1 && gate["noncar"] != true {
            run(
                meter,
                json!({"op":"orientation"}),
                resize::prepare(data, w, h, false),
            )?
            .0
        } else {
            json!({"angle":rotation,"confidence":null})
        };
        Ok::<_, String>(json!({"gate":gate,"tilt":tilt}).to_string())
    })
    .map_err(PyRuntimeError::new_err)
}

type Row = (String, String, f64, usize, usize, usize, usize);
fn verify(meta: &Value, raw: &[u8], w: usize, h: usize) -> Result<(), String> {
    let rows: Vec<Row> =
        serde_json::from_value(meta["masks"].clone()).map_err(|_| "Malformed mask list")?;
    let mut n = 0;
    for (source, name, score, x, y, r, d) in rows {
        if !matches!(source.as_str(), "yolo" | "sam" | "swin" | "damage")
            || name.is_empty()
            || !(0.0..=1.0).contains(&score)
            || x >= r
            || y >= d
            || r > w
            || d > h
        {
            return Err("Invalid result".into());
        }
        n += ((r - x) * (d - y)).div_ceil(8);
    }
    if n.max(1) != raw.len() {
        return Err("Truncated or extra mask data".into());
    }
    Ok(())
}
type Output = Result<(Value, bytes::Bytes), String>;

// The remaining stages own one immutable frame. Only one stage for this
// inspection can be queued at any time, including during CPU mask unpacking.
type StageResults = Result<Vec<(Value, bytes::Bytes)>, String>;
type PyStages<'p> = Vec<(String, Bound<'p, PyBytes>)>;
#[pyclass]
struct Pending {
    task: Option<tokio::task::JoinHandle<StageResults>>,
}
impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(handle) = &self.task {
            handle.abort();
        }
    }
}
#[pymethods]
impl Pending {
    fn finish<'p>(&mut self, py: Python<'p>) -> PyResult<PyStages<'p>> {
        let job = self
            .task
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("RPC already consumed"))?;
        let rt = &STATE
            .get()
            .ok_or_else(|| PyRuntimeError::new_err("No channel"))?
            .0;
        let results = py
            .detach(move || rt.block_on(job))
            .map_err(|_| PyRuntimeError::new_err("GPU task cancelled"))?
            .map_err(PyRuntimeError::new_err)?;
        Ok(results
            .into_iter()
            .map(|(meta, raw)| (meta.to_string(), PyBytes::new(py, &raw)))
            .collect())
    }
}
async fn predict_checked(
    meter: &WaitMeter,
    client: &Triton,
    settings: Value,
    raw: bytes::Bytes,
    w: usize,
    h: usize,
) -> Output {
    let allowed: &[&str] = match settings["op"].as_str() {
        Some("damage") => &["damage", "swin"],
        Some("segment") => &["sam", "yolo"],
        Some("sam") => &["sam"],
        Some("yolo") => &["yolo"],
        _ => return Err("Unknown inference stage".into()),
    };
    let (meta, bits) = meter.infer(client, settings, raw).await?;
    verify(&meta, &bits, w, h)?;
    if meta["masks"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| !allowed.contains(&r[0].as_str().unwrap_or("")))
    {
        return Err("Unexpected inference stage".into());
    }
    Ok((meta, bits))
}
type Pipeline<'p> = (String, Bound<'p, PyBytes>, Option<Pending>);
#[pyfunction]
fn segment<'p>(
    py: Python<'p>,
    data: &[u8],
    w: usize,
    h: usize,
    settings: String,
    meter: &WaitMeter,
) -> PyResult<Pipeline<'p>> {
    input(data, w, h)?;
    let mut opts: Value =
        serde_json::from_str(&settings).map_err(|_| PyValueError::new_err("Invalid settings"))?;
    // A short final YOLO turn keeps completion times close under load.
    // For a single photo keep the original combined parts operation.
    let split = opts["split_parts"] == true && crate::INSPECTIONS.admitted() > 1;
    opts["op"] = json!(if split { "sam" } else { "segment" });
    opts["width"] = json!(w);
    opts["height"] = json!(h);
    let more = opts["with_damage"] == true;
    let (info, bits, pending) = py
        .detach(|| {
            let (rt, client) = STATE.get().ok_or("No channel")?;
            let frame = bytes::Bytes::copy_from_slice(data);
            let (meta, bits) = rt.block_on(predict_checked(
                meter,
                client,
                opts.clone(),
                frame.clone(),
                w,
                h,
            ))?;
            let pending = (more || split).then(|| {
                let meter = meter.clone();
                let job = rt.spawn(async move {
                    let mut results = Vec::new();
                    for (requested, op) in [(more, "damage"), (split, "yolo")] {
                        if requested {
                            opts["op"] = json!(op);
                            results.push(
                                predict_checked(&meter, client, opts.clone(), frame.clone(), w, h)
                                    .await?,
                            );
                        }
                    }
                    Ok(results)
                });
                Pending { task: Some(job) }
            });
            Ok::<_, String>((meta, bits, pending))
        })
        .map_err(PyRuntimeError::new_err)?;
    Ok((info.to_string(), PyBytes::new(py, &bits), pending))
}

#[pyfunction]
fn capacity() -> usize {
    crate::INSPECTIONS.capacity()
}

#[pymodule]
pub fn inference(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crate::fusion::fuse, m)?)?;
    m.add_function(wrap_pyfunction!(crate::codec::encode_runs, m)?)?;
    m.add_function(wrap_pyfunction!(crate::codec::decode_runs, m)?)?;
    m.add_function(wrap_pyfunction!(crate::ownership::portions, m)?)?;
    m.add_function(wrap_pyfunction!(crate::ownership::nearby, m)?)?;
    m.add_function(wrap_pyfunction!(crate::ownership::select, m)?)?;
    m.add_function(wrap_pyfunction!(capacity, m)?)?;
    m.add_function(wrap_pyfunction!(metadata, m)?)?;
    m.add_function(wrap_pyfunction!(preflight, m)?)?;
    m.add_function(wrap_pyfunction!(segment, m)?)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounds() {
        let m = json!({"masks":[["swin","dent",0.7,0,2,6,6]]});
        assert!(verify(&m, &[1; 3], 6, 6).is_ok());
        assert!(verify(&m, &[1; 2], 6, 6).is_err());
        assert!(verify(&m, &[1; 3], 5, 6).is_err());
    }
}
