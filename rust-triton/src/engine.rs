use crate::{resize, wire::Triton};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use serde_json::{Value, json};
use std::sync::OnceLock;
use tokio::runtime::Handle;

static STATE: OnceLock<(Handle, Triton)> = OnceLock::new();
pub fn init(triton: Triton) {
    assert!(STATE.set((Handle::current(), triton)).is_ok());
}

fn run(settings: Value, pixels: Vec<u8>) -> Result<(Value, bytes::Bytes), String> {
    let (rt, server) = STATE.get().ok_or("No channel")?;
    rt.block_on(server.infer(settings, pixels))
}
fn input(raw: &[u8], w: usize, h: usize) -> PyResult<()> {
    if w == 0 || h == 0 || w.max(h) > 12000 || w * h > 24_000_000 || raw.len() != w * h * 3 {
        return Err(PyValueError::new_err("Invalid RGB frame"));
    }
    Ok(())
}
#[pyfunction]
fn metadata(py: Python<'_>) -> PyResult<String> {
    py.detach(|| run(json!({"op":"metadata"}), vec![0]))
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
) -> PyResult<String> {
    input(data, w, h)?;
    if !matches!(rotation, -1 | 0 | 90 | 180 | 270) {
        return Err(PyValueError::new_err("Rotation"));
    }
    py.detach(|| {
        let now = std::time::Instant::now();
        let mut gate = json!({"status":"bypassed"});
        if !force {
            gate = run(json!({"op":"vehicle"}), resize::prepare(data, w, h, true))?.0;
            gate["ms"] = json!(now.elapsed().as_secs_f64() * 1000.);
        }
        let tilt = if rotation == -1 && gate["noncar"] != true {
            run(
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

// Own the damage RPC for exactly one image. No side channel, cache, or second
// mutable GPU context is needed. Part reconciliation can run during this RPC.
#[pyclass]
struct Pending {
    task: Option<tokio::task::JoinHandle<Output>>,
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
    fn finish<'p>(&mut self, py: Python<'p>) -> PyResult<(String, Bound<'p, PyBytes>)> {
        let job = self
            .task
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("RPC already consumed"))?;
        let rt = &STATE
            .get()
            .ok_or_else(|| PyRuntimeError::new_err("No channel"))?
            .0;
        let (meta, raw) = py
            .detach(move || rt.block_on(job))
            .map_err(|_| PyRuntimeError::new_err("GPU task cancelled"))?
            .map_err(PyRuntimeError::new_err)?;
        Ok((meta.to_string(), PyBytes::new(py, &raw)))
    }
}
async fn predict_checked(
    client: &Triton,
    settings: Value,
    raw: bytes::Bytes,
    w: usize,
    h: usize,
) -> Output {
    let damage = settings["op"] == "damage";
    let (meta, bits) = client.infer(settings, raw).await?;
    verify(&meta, &bits, w, h)?;
    if meta["masks"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| matches!(r[0].as_str(), Some("damage" | "swin")) != damage)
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
) -> PyResult<Pipeline<'p>> {
    input(data, w, h)?;
    let mut opts: Value =
        serde_json::from_str(&settings).map_err(|_| PyValueError::new_err("Invalid settings"))?;
    opts["op"] = json!("segment");
    opts["width"] = json!(w);
    opts["height"] = json!(h);
    let more = opts["with_damage"] == true;
    let (info, bits, pending) = py
        .detach(|| {
            let (rt, client) = STATE.get().ok_or("No channel")?;
            let frame = bytes::Bytes::copy_from_slice(data);
            let (meta, bits) =
                rt.block_on(predict_checked(client, opts.clone(), frame.clone(), w, h))?;
            let pending = more.then(|| {
                opts["op"] = json!("damage");
                Pending {
                    task: Some(rt.spawn(predict_checked(client, opts, frame, w, h))),
                }
            });
            Ok::<_, String>((meta, bits, pending))
        })
        .map_err(PyRuntimeError::new_err)?;
    Ok((info.to_string(), PyBytes::new(py, &bits), pending))
}

#[pymodule]
pub fn inference(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crate::fusion::fuse, m)?)?;
    m.add_function(wrap_pyfunction!(crate::codec::encode_runs, m)?)?;
    m.add_function(wrap_pyfunction!(crate::codec::decode_runs, m)?)?;
    m.add_function(wrap_pyfunction!(crate::ownership::portions, m)?)?;
    m.add_function(wrap_pyfunction!(crate::ownership::nearby, m)?)?;
    m.add_function(wrap_pyfunction!(crate::ownership::select, m)?)?;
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
