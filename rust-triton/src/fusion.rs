//! Sided aggregation followed by connected YOLO extensions. Keep source order,
//! side labels, and original coverage for the dashboard and audit records.
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use serde_json::{Value, json};

#[derive(Clone)]
struct Bits(Vec<u64>);
impl Bits {
    fn from_bytes(v: &[u8]) -> Self {
        let mut data = Vec::with_capacity(v.len().div_ceil(8));
        for chunk in v.chunks(8) {
            let mut x = [0; 8];
            x[..chunk.len()].copy_from_slice(chunk);
            data.push(u64::from_le_bytes(x));
        }
        Self(data)
    }
    fn zero(n: usize) -> Self {
        Self(vec![0; n.div_ceil(64)])
    }
    fn count(&self) -> usize {
        self.0.iter().map(|a| a.count_ones() as usize).sum()
    }
    fn overlap(&self, other: &Self) -> usize {
        self.0
            .iter()
            .zip(&other.0)
            .map(|(&x, &y)| (x & y).count_ones() as usize)
            .sum()
    }
    fn include(&mut self, other: &Self) {
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a |= b;
        }
    }
    fn except(&self, other: &Self) -> Self {
        Self(self.0.iter().zip(&other.0).map(|(&a, &b)| a & !b).collect())
    }
    fn get(&self, p: usize) -> bool {
        self.0[p / 64] & (1 << (p % 64)) != 0
    }
    fn take(&mut self, p: usize) -> bool {
        let bit = 1u64 << (p % 64);
        let v = &mut self.0[p / 64];
        let found = *v & bit != 0;
        *v &= !bit;
        found
    }
    fn bytes<'p>(&self, py: Python<'p>) -> Bound<'p, PyBytes> {
        let bytes: Vec<_> = self.0.iter().flat_map(|v| v.to_le_bytes()).collect();
        PyBytes::new(py, &bytes)
    }
    // Traverse only components with unclaimed pixels. A component must touch
    // its matched SAM instance. A one-pixel diagonal counts as connected.
    fn connected(&self, base: &Self, free: &Self, w: usize, h: usize) -> Self {
        let mut result = Self::zero(w * h);
        let mut visited = self.clone();
        let mut todo = Vec::new();
        for (i, word) in free.0.iter().enumerate() {
            let mut rest = *word;
            while rest != 0 {
                let seed = i * 64 + rest.trailing_zeros() as usize;
                rest &= rest - 1;
                if !visited.take(seed) {
                    continue;
                }
                todo.clear();
                todo.push(seed);
                let mut keep = false;
                let mut cursor = 0;
                while cursor < todo.len() {
                    let pos = todo[cursor];
                    cursor += 1;
                    keep |= base.get(pos);
                    let (x, y) = (pos % w, pos / w);
                    for row in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                        for col in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                            let offset = row * w + col;
                            if visited.take(offset) {
                                todo.push(offset);
                            }
                        }
                    }
                }
                if keep {
                    for &px in &todo {
                        if free.get(px) {
                            result.0[px / 64] |= 1u64 << (px % 64);
                        }
                    }
                }
            }
        }
        result
    }
}

type Input<'p> = (String, String, String, f64, bool, Bound<'p, PyBytes>);
struct Instance {
    label: String,
    lower: String,
    family: String,
    score: f64,
    sided: bool,
    area: usize,
    mask: Bits,
}
struct Panel {
    idx: usize,
    joined: bool,
    modified: bool,
    mask: Bits,
}
type Fused<'p> = (
    Vec<(usize, bool, Option<Bound<'p, PyBytes>>)>,
    String,
    Bound<'p, PyBytes>,
);

#[pyfunction]
pub fn fuse<'p>(
    py: Python<'p>,
    data: Vec<Input<'p>>,
    n_sam: usize,
    shape: (usize, usize),
    limits: (f64, f64, f64),
) -> PyResult<Fused<'p>> {
    let (h, w) = shape;
    let len = h.saturating_mul(w);
    if len == 0 || h > 2048 || w > 2048 || n_sam > data.len() {
        return Err(PyValueError::new_err("Invalid part frame"));
    }
    let mut inputs = Vec::new();
    for (label, lower, family, score, sided, packed) in data {
        let raw = packed.as_bytes();
        if raw.len() != len.div_ceil(8)
            || (len % 8 != 0 && raw[raw.len() - 1] >> (len % 8) != 0)
            || !score.is_finite()
        {
            return Err(PyValueError::new_err("Invalid part observations"));
        }
        let mask = Bits::from_bytes(raw);
        inputs.push(Instance {
            area: mask.count(),
            mask,
            label,
            lower,
            family,
            score,
            sided,
        });
    }
    let mut order: Vec<_> = (n_sam..inputs.len()).collect();
    order.sort_by(|&a, &b| inputs[b].score.total_cmp(&inputs[a].score));
    let mut accepted: Vec<usize> = vec![];
    let mut log: Vec<Value> = vec![];
    for &i in order.iter().filter(|&&i| inputs[i].sided) {
        let it = &inputs[i];
        if accepted.iter().any(|&j| {
            let other = &inputs[j];
            if other.family != it.family {
                return false;
            }
            let common = it.mask.overlap(&other.mask);
            let union = it.area + other.area - common;
            union > 0 && common * 2 >= union
        }) {
            log.push(
                json!({"label":it.label,"confidence":it.score,"action":"skipped",
                "reason":"Another higher-confidence sided detection covers this instance",
                "added_pixels":0,"sam_instance":null}),
            );
        } else {
            accepted.push(i);
        }
    }
    let mut original = Bits::zero(len);
    let mut assigned = vec![Vec::new(); accepted.len()];
    let mut panels = Vec::new();
    for (i, it) in inputs.iter().take(n_sam).enumerate() {
        original.include(&it.mask);
        let mut best = None;
        for (k, &j) in accepted.iter().enumerate() {
            let other = &inputs[j];
            if it.family != other.family {
                continue;
            }
            let shared = it.mask.overlap(&other.mask);
            let smaller = it.area.min(other.area);
            let union = it.area + other.area - shared;
            if smaller > 0 && 2 * shared >= smaller && 10 * shared >= union {
                let key = (shared as f64 / union as f64, other.score, k);
                if best.is_none_or(|prev| key > prev) {
                    best = Some(key)
                }
            }
        }
        if let Some((_, _, k)) = best {
            assigned[k].push(i);
        } else {
            panels.push(Panel {
                idx: i,
                joined: false,
                modified: false,
                mask: it.mask.clone(),
            });
        }
    }
    let mut claimed = original.clone();
    for (&j, group) in accepted.iter().zip(assigned) {
        let it = &inputs[j];
        let mut combined = it.mask.clone();
        let mut covered = Bits::zero(len);
        for &i in &group {
            covered.include(&inputs[i].mask)
        }
        combined.include(&covered);
        claimed.include(&combined);
        let joined = !group.is_empty();
        log.push(json!({
            "label":it.label,"confidence":it.score,
            "action":if joined {"aggregated"}else{"added_sided"},
            "reason":if joined {"Union of matching masks with YOLO side"}else{"Additional sided part from YOLO"},
            "sam_instances":group.iter().map(|i|i+1).collect::<Vec<_>>(),
            "sam_labels":group.iter().map(|&i|&inputs[i].label).collect::<Vec<_>>(),
            "mask_pixels":it.area,"aggregate_pixels":combined.count(),
            "added_pixels":combined.except(&covered).count(),"sam_instance":null
        }));
        panels.push(Panel {
            idx: j,
            joined,
            modified: true,
            mask: combined,
        });
    }
    // Subsequent offers are always compared to the initial set, while
    // eligibility for new pixels reflects all earlier accepted offers.
    let reference: Vec<_> = panels
        .iter()
        .map(|p| (p.idx, p.mask.clone(), p.mask.count()))
        .collect();
    let min_pixels = (0.0002 * len as f64).round_ties_even().max(24.);
    for &i in order
        .iter()
        .filter(|&&i| !inputs[i].sided && inputs[i].area > 0)
    {
        let it = &inputs[i];
        let free = it.mask.except(&claimed);
        let uncovered = free.count();
        let mut best = (0., None);
        let mut same = (0., None);
        for (k, (idx, outline, area)) in reference.iter().enumerate() {
            let shared = outline.overlap(&it.mask);
            if shared == 0 {
                continue;
            }
            let key = (shared as f64 / (it.area + area - shared) as f64, Some(k));
            if key > best {
                best = key
            }
            if it.family == inputs[*idx].lower && key > same {
                same = key
            }
        }
        let mut action = "skipped";
        let mut reason = "Too much overlap with the existing masks or too few uncovered pixels";
        let mut added = 0;
        let mut extended = None;
        if let Some(k) = same.1.filter(|_| same.0 >= limits.0) {
            reason = "Matching SAM part already covers nearly all usable pixels";
            let need = min_pixels.max(limits.2 * it.area as f64);
            if uncovered as f64 >= need {
                let extension = it.mask.connected(&panels[k].mask, &free, w, h);
                let size = extension.count();
                if size as f64 >= need {
                    added = size;
                    panels[k].mask.include(&extension);
                    panels[k].modified = true;
                    claimed.include(&extension);
                    action = "extended";
                    extended = Some(k + 1);
                    reason = "Matching SAM part with a connected uncovered region";
                }
            }
        } else if uncovered as f64 >= min_pixels.max(limits.1 * it.area as f64) {
            added = uncovered;
            claimed.include(&free);
            panels.push(Panel {
                idx: i,
                joined: false,
                modified: true,
                mask: free,
            });
            action = "added";
            reason = "Most of this part lies outside the existing masks";
        }
        log.push(json!({"label":it.label,"confidence":it.score,"action":action,"reason":reason,
            "mask_pixels":it.area,"uncovered_pixels":uncovered,"added_pixels":added,"sam_instance":extended,
            "closest_sam_label":best.1.map(|k|&inputs[reference[k].0].label),"closest_sam_iou":best.0}));
    }
    let result = panels
        .into_iter()
        .map(|p| (p.idx, p.joined, p.modified.then(|| p.mask.bytes(py))))
        .collect();
    Ok((
        result,
        Value::Array(log).to_string(),
        claimed.except(&original).bytes(py),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn extension_must_touch() {
        let base = Bits(vec![1]);
        let other = Bits(vec![1 + 32 + 1024 + 8]);
        let free = other.except(&base);
        assert_eq!(other.connected(&base, &free, 4, 4).0[0], 32 + 1024);
    }
}
