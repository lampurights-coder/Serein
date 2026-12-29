//! Full-frame part shares. A scratch is measured before considering neighbors.
//! Preserve input order for equal scores and avoid allocating one new image per candidate.
use pyo3::{
    buffer::{PyBuffer, ReadOnlyCell},
    exceptions::PyValueError,
    prelude::*,
};
type Mask<'a> = &'a [ReadOnlyCell<u8>];
type Info = (String, String, bool, f64);
type ResultRows = (Vec<(usize, f64)>, Option<&'static str>);
const AMBIG: &str = "Competing part masks overlap this damage";
const NONE: &str = "No sufficiently supported part overlap";

struct Scene<'a> {
    info: &'a [Info],
    panels: Vec<Mask<'a>>,
    mark: Mask<'a>,
    width: usize,
    active: Vec<usize>,
}
fn hits(m: Mask, at: &[usize]) -> usize {
    at.iter().map(|&i| (m[i].get() != 0) as usize).sum()
}
fn area(m: Mask) -> usize {
    m.iter().map(|x| (x.get() != 0) as usize).sum()
}
fn common_union(a: Mask, b: Mask) -> (f64, f64) {
    let (mut common, mut union) = (0usize, 0usize);
    for (x, y) in a.iter().zip(b) {
        let (i, j) = (x.get() != 0, y.get() != 0);
        common += (i & j) as usize;
        union += (i | j) as usize;
    }
    (common as f64, union as f64)
}
fn coincident(a: Mask, b: Mask, cut: f64) -> bool {
    let (intersection, union) = common_union(a, b);
    intersection >= cut * union
}
fn center(m: Mask, w: usize) -> (f64, f64) {
    let (mut cnt, mut sum_x, mut sum_y) = (0usize, 0usize, 0usize);
    for (y, row) in m.chunks_exact(w).enumerate() {
        let mut count = 0;
        for (x, px) in row.iter().enumerate() {
            if px.get() != 0 {
                count += 1;
                sum_x += x;
            }
        }
        cnt += count;
        sum_y += y * count;
    }
    (sum_x as f64 / cnt as f64, sum_y as f64 / cnt as f64)
}

impl Scene<'_> {
    fn duplicate(&self, i: usize, j: usize) -> bool {
        let (a, b) = (&self.info[i], &self.info[j]);
        a.0 == b.0 && a.1 == b.1 && coincident(self.panels[i], self.panels[j], 0.90)
    }
    fn supported_pair(&self, rows: &[(usize, f64)], door: (f64, f64)) -> Option<ResultRows> {
        if rows.len() != 2 {
            return None;
        }
        let [(i, s), (j, t)] = [rows[0], rows[1]];
        let (a, b) = (&self.info[i], &self.info[j]);
        if a.2 == b.2
            || matches!(
                (a.1.as_str(), b.1.as_str()),
                ("left", "right") | ("right", "left")
            )
        {
            return None;
        }
        let pair = |p: &str, q: &str| (a.0 == p && b.0 == q) || (b.0 == p && a.0 == q);
        let fender = pair("front_fender", "rear_quarter_panel");
        let (min, limit, reason) = if pair("front_door", "rear_door") {
            (door.0, door.1, "SAM and YOLO agree on the door label")
        } else if fender {
            (
                0.70,
                0.85,
                "SAM and YOLO agree on the panel above the wheel",
            )
        } else if pair("rear_quarter_panel", "trunk_lid") {
            (0.85, 0.85, "SAM and YOLO agree on the rear panel label")
        } else {
            return None;
        };
        let winner = if a.2 { rows[0] } else { rows[1] };
        if s.min(t) < min || (fender && winner.1 < 0.85) {
            return None;
        }
        let (c, u) = common_union(self.panels[i], self.panels[j]);
        if c < limit * u
            && (!fender
                || c < 0.75 * u
                || c < 0.95 * area(self.panels[if a.2 { j } else { i }]) as f64)
        {
            return None;
        }
        Some((vec![winner], Some(reason)))
    }
    fn direct(&self, threshold: f64, dent: bool, door: (f64, f64)) -> ResultRows {
        if self.active.is_empty() {
            return (vec![], Some("empty component"));
        }
        let n = self.active.len() as f64;
        let mut all: Vec<_> = self
            .panels
            .iter()
            .enumerate()
            .map(|(i, &m)| (i, hits(m, &self.active) as f64 / n))
            .filter(|x| x.1 >= threshold)
            .collect();
        if all.is_empty() {
            return (vec![], Some(NONE));
        }
        if all.len() == 1 {
            return (all, None);
        }
        all.sort_by(|&(i, s), &(j, t)| {
            self.info[j]
                .2
                .cmp(&self.info[i].2)
                .then(t.total_cmp(&s))
                .then(self.info[j].3.total_cmp(&self.info[i].3))
        });
        let mut unique: Vec<(usize, f64)> = Vec::new();
        for row in all {
            if self.info[row.0].0.is_empty()
                || !unique.iter().any(|&(j, _)| self.duplicate(row.0, j))
            {
                unique.push(row)
            }
        }
        unique.sort_by_key(|x| x.0);
        if unique.len() == 1 {
            return (unique, None);
        }
        let mut exclusive = vec![0usize; self.info.len()];
        let mut shared = 0;
        for &pos in &self.active {
            let mut owner = None;
            for &(i, _) in &unique {
                if self.panels[i][pos].get() != 0 {
                    if owner.is_some() {
                        shared += 1;
                        owner = None;
                        break;
                    }
                    owner = Some(i)
                }
            }
            if let Some(i) = owner {
                exclusive[i] += 1
            }
        }
        let direct: Vec<_> = unique
            .iter()
            .copied()
            .filter(|&(i, _)| exclusive[i] as f64 / n >= threshold)
            .collect();
        if direct.len() == 1 {
            return (direct, None);
        }
        if direct.is_empty() {
            let first = &self.info[unique[0].0].0;
            if matches!(first.as_str(), "front_bumper" | "rear_bumper")
                && unique.iter().all(|&(i, _)| self.info[i].0 == *first)
            {
                let best = *unique
                    .iter()
                    .rev()
                    .max_by(|&&(i, s), &&(j, t)| {
                        s.total_cmp(&t)
                            .then(self.info[i].3.total_cmp(&self.info[j].3))
                    })
                    .unwrap();
                if best.1 >= 0.5 {
                    return (
                        vec![best],
                        Some("Overlapping masks identify the same bumper"),
                    );
                }
            }
            if let Some(win) = self.supported_pair(&unique, door) {
                return win;
            }
            if dent {
                let has = |key: &str| unique.iter().any(|&(i, _)| self.info[i].0 == key);
                if has("hood")
                    && has("trunk_lid")
                    && unique.len() == 2
                    && unique.iter().all(|x| x.1 >= 0.85)
                {
                    let trunk = *unique
                        .iter()
                        .find(|x| self.info[x.0].0 == "trunk_lid")
                        .unwrap();
                    if coincident(self.panels[unique[0].0], self.panels[unique[1].0], 0.70)
                        && self.rear_context(trunk.0)
                    {
                        return (
                            vec![trunk],
                            Some("Nearby rear bumper and tail light identify the trunk lid"),
                        );
                    }
                }
                if !((has("front_fender") && has("rear_quarter_panel"))
                    || (has("hood") && has("trunk_lid")))
                {
                    let (x, y) = center(self.mark, self.width);
                    let mut d: Vec<_> = unique
                        .iter()
                        .map(|&r| {
                            let (u, v) = center(self.panels[r.0], self.width);
                            ((x - u).powi(2) + (y - v).powi(2), r)
                        })
                        .collect();
                    d.sort_by(|a, b| a.0.total_cmp(&b.0));
                    if d[1].0 - d[0].0 > 1e-9 + 1e-9 * d[0].0 {
                        return (
                            vec![d[0].1],
                            Some("Nearest part center among overlapping masks"),
                        );
                    }
                }
            }
        }
        let shared = shared as f64 / n;
        let crossing = dent
            && direct.len() == 2
            && unique.len() == 2
            && self.info[direct[0].0].0 != self.info[direct[1].0].0
            && direct.iter().all(|x| x.1 > 2. * shared);
        if direct.is_empty()
            || (shared > 0.12 && !crossing)
            || (shared > 0. && direct.len() != unique.len())
        {
            return (vec![], Some(AMBIG));
        }
        for (k, &(i, _)) in direct.iter().enumerate() {
            if direct[k + 1..]
                .iter()
                .any(|&(j, _)| coincident(self.panels[i], self.panels[j], door.1))
            {
                return (vec![], Some(AMBIG));
            }
        }
        (direct, None)
    }
    fn rear_context(&self, trunk: usize) -> bool {
        let h = self.mark.len() / self.width;
        let radius = (0.025 * (self.width as f64).hypot(h as f64))
            .round_ties_even()
            .max(2.) as usize;
        let mut rear = 0u8;
        let near = distance_field(self.panels[trunk], self.width, radius);
        for (i, (label, _, confirmed, _)) in self.info.iter().enumerate() {
            if !confirmed {
                continue;
            }
            let code = match label.as_str() {
                "rear_bumper" => 1,
                "tail_light" => 2,
                "front_bumper" | "headlight" => 4,
                _ => continue,
            };
            let panel = self.panels[i];
            let count = panel
                .iter()
                .zip(&near)
                .filter(|(a, b)| a.get() != 0 && **b)
                .count();
            if count as f64 >= (0.01 * area(panel) as f64).max(1.) {
                rear |= code;
            }
        }
        rear == 3
    }
}

// A disk is the union of horizontal runs from successive rows. The radius is
// measured between pixel centers, including both endpoints just like EDT <= r.
fn distance_field(m: Mask, w: usize, r: usize) -> Vec<bool> {
    let mut near = vec![false; m.len()];
    let h = m.len() / w;
    for (y, row) in m.chunks_exact(w).enumerate() {
        let mut x = 0;
        while x < w {
            if row[x].get() == 0 {
                x += 1;
                continue;
            }
            let start = x;
            while x < w && row[x].get() != 0 {
                x += 1
            }
            for j in y.saturating_sub(r)..=(y + r).min(h - 1) {
                let dx = (r * r - y.abs_diff(j).pow(2)).isqrt();
                near[j * w + start.saturating_sub(dx)..j * w + (x + dx).min(w)].fill(true);
            }
        }
    }
    near
}

fn pixels<'p>(py: Python<'p>, m: &'p PyBuffer<u8>) -> PyResult<Mask<'p>> {
    m.as_slice(py)
        .ok_or_else(|| PyValueError::new_err("expected contiguous mask"))
}

#[pyfunction]
pub fn portions(
    py: Python<'_>,
    mark: PyBuffer<u8>,
    panels: Vec<PyBuffer<u8>>,
    info: Vec<Info>,
    threshold: f64,
    dent: bool,
    door: (f64, f64),
) -> PyResult<ResultRows> {
    let data = pixels(py, &mark)?;
    if mark.dimensions() != 2
        || data.is_empty()
        || panels.len() != info.len()
        || panels.iter().any(|m| m.shape() != mark.shape())
    {
        return Err(PyValueError::new_err("different frames"));
    }
    let masks = panels
        .iter()
        .map(|p| pixels(py, p))
        .collect::<PyResult<Vec<_>>>()?;
    let mut active = Vec::new();
    for (i, p) in data.iter().enumerate() {
        if p.get() != 0 {
            active.push(i)
        }
    }
    let scene = Scene {
        info: &info,
        panels: masks,
        mark: data,
        width: mark.shape()[1],
        active,
    };
    Ok(scene.direct(threshold, dent, door))
}

#[pyfunction]
pub fn nearby<'p>(
    py: Python<'p>,
    mark: PyBuffer<u8>,
    panel: PyBuffer<u8>,
    radius: usize,
) -> PyResult<Bound<'p, pyo3::types::PyBytes>> {
    if mark.dimensions() != 2
        || mark.shape() != panel.shape()
        || radius > 4096
        || mark.shape()[1] == 0
    {
        return Err(PyValueError::new_err("Invalid distance frame"));
    }
    let near = distance_field(pixels(py, &panel)?, mark.shape()[1], radius);
    let result: Vec<u8> = pixels(py, &mark)?
        .iter()
        .zip(near)
        .filter(|(p, _)| p.get() != 0)
        .map(|(_, v)| v as u8)
        .collect();
    Ok(pyo3::types::PyBytes::new(py, &result))
}
#[pyfunction]
pub fn select(
    py: Python<'_>,
    masks: Vec<PyBuffer<u8>>,
    labels: Vec<String>,
    scores: Vec<f64>,
) -> PyResult<Vec<usize>> {
    if masks.len() != labels.len()
        || scores.len() != labels.len()
        || masks.iter().any(|m| m.shape() != masks[0].shape())
    {
        return Err(PyValueError::new_err("Different instance shapes"));
    }
    let masks = masks
        .iter()
        .map(|p| pixels(py, p))
        .collect::<PyResult<Vec<_>>>()?;
    let mut ids: Vec<_> = (0..labels.len()).collect();
    ids.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
    let mut kept = Vec::new();
    for i in ids {
        if !kept
            .iter()
            .any(|&j| labels[i] == labels[j] && coincident(masks[i], masks[j], 0.50))
        {
            kept.push(i)
        }
    }
    kept.sort_unstable();
    Ok(kept)
}
