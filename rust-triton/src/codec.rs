//! Row-major zero-first run lengths. Match the archived uint32 little-endian format.
use pyo3::{
    buffer::PyBuffer,
    exceptions::PyValueError,
    prelude::*,
    types::{PyByteArray, PyBytes},
};
type Box4 = (usize, usize, usize, usize);
type RunRecord<'p> = (Box4, usize, Bound<'p, PyBytes>);
#[pyfunction]
pub fn encode_runs<'p>(py: Python<'p>, m: PyBuffer<u8>) -> PyResult<RunRecord<'p>> {
    let pixels = m
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("Contiguous mask required"))?;
    if m.dimensions() != 2 || pixels.is_empty() || pixels.len() > 2048 * 2048 {
        return Err(PyValueError::new_err("Invalid mask size"));
    }
    let w = m.shape()[1];
    let mut x0 = w;
    let mut x1 = 0;
    let mut y0 = m.shape()[0];
    let mut y1 = 0;
    // Search the margins only. Reading whole frames repeatedly dominates small defects.
    for (y, row) in pixels.chunks_exact(w).enumerate() {
        let Some(left) = row.iter().position(|v| v.get() != 0) else {
            continue;
        };
        x0 = x0.min(left);
        x1 = x1.max(row.iter().rposition(|v| v.get() != 0).unwrap() + 1);
        y0 = y0.min(y);
        y1 = y + 1;
    }
    if x1 == 0 {
        return Err(PyValueError::new_err("Expected one nonempty mask"));
    }
    let mut runs = Vec::with_capacity(8 * (y1 - y0));
    let mut last = false;
    let mut count = 0u32;
    let mut total = 0usize;
    for row in pixels[y0 * w..y1 * w].chunks_exact(w) {
        for p in &row[x0..x1] {
            let bit = p.get() != 0;
            if bit != last {
                runs.extend_from_slice(&count.to_le_bytes());
                count = 0;
                last = bit;
            }
            total += bit as usize;
            count += 1;
        }
    }
    runs.extend_from_slice(&count.to_le_bytes());
    Ok(((x0, y0, x1 - x0, y1 - y0), total, PyBytes::new(py, &runs)))
}

fn expand(out: &mut [u8], runs: &[u8], b: Box4, fw: usize, area: usize) -> bool {
    let (x, y, w, h) = b;
    if runs.len() % 4 != 0 || runs.len() > 4 * (w * h + 1) || area == 0 {
        return false;
    }
    let (mut pos, mut ones) = (0, 0);
    for (i, word) in runs.chunks_exact(4).enumerate() {
        let count = u32::from_le_bytes(word.try_into().unwrap()) as usize;
        if count > w * h - pos || (count == 0 && i != 0) {
            return false;
        }
        let end = pos + count;
        if i % 2 == 1 {
            ones += count;
            while pos < end {
                let col = pos % w;
                let offset = (y + pos / w) * fw + x + col;
                let span = (w - col).min(end - pos);
                out[offset..offset + span].fill(1);
                pos += span;
            }
        }
        pos = end;
    }
    pos == w * h && ones == area
}

#[pyfunction]
pub fn decode_runs<'p>(
    py: Python<'p>,
    runs: &[u8],
    b: Box4,
    frame: (usize, usize),
    area: usize,
) -> PyResult<Bound<'p, PyByteArray>> {
    let (fw, fh) = frame;
    let (x, y, w, h) = b;
    if w == 0
        || h == 0
        || x >= fw
        || y >= fh
        || w > fw - x
        || h > fh - y
        || fw.saturating_mul(fh) > 2048 * 2048
    {
        return Err(PyValueError::new_err("Invalid crop"));
    }
    PyByteArray::new_with(py, fw * fh, |out| {
        out.fill(0);
        if expand(out, runs, b, fw, area) {
            Ok(())
        } else {
            Err(PyValueError::new_err("Mask counts do not match"))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(counts: &[u32], area: usize) -> (bool, [u8; 16]) {
        let bytes = counts
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let mut out = [0; 16];
        let ok = expand(&mut out, &bytes, (1, 1, 2, 2), 4, area);
        (ok, out)
    }
    #[test]
    fn crosses_row() {
        assert_eq!(
            run(&[1, 2, 1], 2),
            (true, [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
        );
        assert!(run(&[0, 4], 4).0);
    }
    #[test]
    fn invalid_rle() {
        for (r, n) in [
            (vec![1, 0, 1, 2], 2),
            (vec![1, 1], 1),
            (vec![0, u32::MAX], 2),
            (vec![0, 4], 3),
            (vec![4], 0),
        ] {
            assert!(!run(&r, n).0);
        }
    }
}
