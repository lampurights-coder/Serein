//! Separable resampling with the same two 8-bit rounding steps as the reference.
//! The gate uses a fractional center crop. Orientation uses a 128-grey letterbox.
struct Tap {
    start: usize,
    coeff: Vec<i32>,
}
const SHIFT: usize = 22;
fn weights(input: usize, output: usize, start: f64, span: f64, cubic: bool) -> Vec<Tap> {
    let scale = span / output as f64;
    let filter = scale.max(1.);
    let radius = if cubic { 2. * filter } else { filter };
    (0..output)
        .map(|i| {
            let center = start + (i as f64 + 0.5) * scale;
            let a = (center - radius + 0.5) as usize;
            let b = ((center + radius + 0.5) as usize).min(input);
            let f: Vec<_> = (a..b)
                .map(|j| {
                    let t = ((j as f64 - center + 0.5) / filter).abs();
                    if !cubic {
                        (1.0 - t).max(0.)
                    } else if t < 1. {
                        ((1.5 * t - 2.5) * t) * t + 1.
                    } else if t < 2. {
                        ((t - 5.) * t + 8.) * t * (-0.5) + 2.
                    } else {
                        0.
                    }
                })
                .collect();
            let sum: f64 = f.iter().sum();
            Tap {
                start: a,
                coeff: f
                    .iter()
                    .map(|x| ((x / sum) * ((1 << SHIFT) as f64)).round() as i32)
                    .collect(),
            }
        })
        .collect()
}
fn clip(v: i32) -> u8 {
    (v >> SHIFT).clamp(0, 255) as u8
}
pub fn prepare(data: &[u8], w: usize, h: usize, gate: bool) -> Vec<u8> {
    let n = if gate { 256 } else { 224 };
    let (nw, nh, x, y, width, height) = if gate {
        let s = w.min(h);
        (n, n, (w - s) as f64 / 2., (h - s) as f64 / 2., s, s)
    } else {
        let scale = n as f64 / w.max(h) as f64;
        let dim = |d: usize| ((scale * d as f64).round_ties_even() as usize).max(1);
        (dim(w), dim(h), 0., 0., w, h)
    };
    let wx = weights(w, nw, x, width as f64, !gate);
    let wy = weights(h, nh, y, height as f64, !gate);
    let mut row = vec![0u8; h * nw * 3];
    let mut out = vec![128u8; n * n * 3];
    let hx = (n - nw) / 2;
    let hy = (n - nh) / 2;
    let first = wy[0].start;
    let last = &wy[nh - 1];
    for r in first..last.start + last.coeff.len() {
        for (col, tap) in wx.iter().enumerate() {
            let mut v = [1 << (SHIFT - 1); 3];
            let offset = (r * w + tap.start) * 3;
            for (pixel, &z) in data[offset..].chunks_exact(3).zip(&tap.coeff) {
                v[0] += pixel[0] as i32 * z;
                v[1] += pixel[1] as i32 * z;
                v[2] += pixel[2] as i32 * z;
            }
            let dst = (r * nw + col) * 3;
            row[dst..dst + 3].copy_from_slice(&v.map(clip));
        }
    }
    let mut v = vec![0; nw * 3];
    for (r, tap) in wy.iter().enumerate() {
        v.fill(1 << (SHIFT - 1));
        for (p, &z) in row[tap.start * nw * 3..]
            .chunks_exact(nw * 3)
            .zip(&tap.coeff)
        {
            for (a, &b) in v.iter_mut().zip(p) {
                *a += b as i32 * z;
            }
        }
        let dst = ((r + hy) * n + hx) * 3;
        for (p, &q) in out[dst..dst + nw * 3].iter_mut().zip(&v) {
            *p = clip(q);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn solid_crop() {
        for (w, h) in [(16, 18), (100, 100), (401, 200), (120, 467)] {
            let d = prepare(&vec![239; w * h * 3], w, h, true);
            assert_eq!(d, vec![239; 256 * 256 * 3])
        }
    }
    #[test]
    fn padded() {
        let d = prepare(&vec![0; 200 * 100 * 3], 200, 100, false);
        assert_eq!(d[0], 128);
        assert_eq!(d[112 * 224 * 3], 0);
        assert_eq!(d[d.len() - 1], 128)
    }
}
