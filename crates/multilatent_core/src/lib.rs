// PyO3 extension module: thin adapters over crates/multilatent_core/src/*.rs.
// Math lives in submodules; this file only registers names into `_core`.

use pyo3::prelude::*;
pub mod rope;
use numpy::PyReadonlyArray1;

#[pymodule]
fn _core(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(yarn_inv_freq, m)?)?;
    m.add_function(wrap_pyfunction!(rope_freqs, m)?)?;
    m.add_function(wrap_pyfunction!(apply_rope, m)?)?;
    Ok(())
}

#[pyfunction]
fn yarn_inv_freq(
    dim: usize,
    base: f32,
    scale: f32,
    alpha: f32,
    beta: f32,
    orig_ctx: usize,
) -> Vec<f32> {
    rope::yarn_inv_freq(dim, base, scale, alpha, beta, orig_ctx)
}

#[pyfunction]
fn rope_freqs(dim: usize, base: f32, pos: usize) -> (Vec<f32>, Vec<f32>) {
    rope::rope_freqs(dim, base, pos)
}

#[pyfunction]
fn apply_rope(x: PyReadonlyArray1<f32>, cos: Vec<f32>, sin: Vec<f32>) -> PyResult<Vec<f32>> {
    rope::apply_rope(x, cos, sin)
}
