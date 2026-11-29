use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
pub fn yarn_inv_freq(
    dim: usize,
    base: f32,
    scale: f32,
    alpha: f32,
    beta: f32,
    orig_ctx: usize,
) -> Vec<f32> {
    (0..dim / 2)
        .map(|i| {
            let theta = 1.0 / base.powf(2.0 * i as f32 / dim as f32);
            let lambda = 2.0 * std::f32::consts::PI / theta;
            let r = orig_ctx as f32 / lambda;
            let gamma = ((r - alpha) / (beta - alpha)).clamp(0.0, 1.0);
            (1.0 - gamma) * (theta / scale) + (gamma * theta)
        })
        .collect()
}

pub fn rope_freqs(dim: usize, base: f32, pos: usize) -> (Vec<f32>, Vec<f32>) {
    let freqs: Vec<f32> = (0..dim / 2)
        .map(|i| 1.0 / (base).powf(2.0 * i as f32 / dim as f32))
        .collect();
    let angles: Vec<f32> = freqs.iter().map(|f| f * pos as f32).collect();
    let cos: Vec<f32> = angles.iter().map(|i| i.cos()).collect();
    let sin: Vec<f32> = angles.iter().map(|i| i.sin()).collect();
    (cos, sin)
}

pub fn apply_rope(x: PyReadonlyArray1<f32>, cos: Vec<f32>, sin: Vec<f32>) -> PyResult<Vec<f32>> {
    let xs: &[f32] = x.as_slice()?;
    let n = xs.len() / 2;
    let mut out = Vec::with_capacity(xs.len());
    for i in 0..n {
        out.push(xs[2 * i] * cos[i] - xs[2 * i + 1] * sin[i]);
        out.push(xs[2 * i] * sin[i] + xs[2 * i + 1] * cos[i]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    // use super::* imports the parent module's items (here: yarn_inv_freq) into the test's scope.
    use super::*;

    #[test]
    fn last_entry_is_theta_over_8() {
        let out = yarn_inv_freq(64, 10000.0, 8.0, 1.0, 32.0, 2048);
        assert_eq!(out.len(), 32);
        let theta_last = 10000f32.powf(-2.0 * 31.0 / 64.0);
        assert!((out[31] - theta_last / 8.0).abs() < 1e-6);
    }
}
