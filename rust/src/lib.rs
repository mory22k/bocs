use nalgebra::{Cholesky, DMatrix, DVector};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Gamma, StandardNormal};

const EPSILON: f64 = 1e-15;

#[pyfunction]
fn hello_from_rust() -> &'static str {
    "Hello from bocs rust extension!"
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn horseshoe_gibbs_sample<'py>(
    py: Python<'py>,
    train_x: PyReadonlyArray2<'_, f64>,
    train_y: PyReadonlyArray1<'_, f64>,
    weight: PyReadonlyArray1<'_, f64>,
    sigma2: f64,
    tau2: f64,
    lamb2: PyReadonlyArray1<'_, f64>,
    a_sigma2: f64,
    b_sigma2: f64,
    num_mcs: usize,
    continue_after_failure: bool,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    f64,
    f64,
    Bound<'py, PyArray1<f64>>,
)> {
    let x_view = train_x.as_array();
    let y_view = train_y.as_array();
    let weight_view = weight.as_array();
    let lamb2_view = lamb2.as_array();

    let (n, p) = x_view.dim();
    if y_view.len() != n {
        return Err(PyValueError::new_err(format!(
            "train_y must have length {n}, but got {}.",
            y_view.len()
        )));
    }
    if weight_view.len() != p {
        return Err(PyValueError::new_err(format!(
            "weight must have length {p}, but got {}.",
            weight_view.len()
        )));
    }
    if lamb2_view.len() != p {
        return Err(PyValueError::new_err(format!(
            "lamb2 must have length {p}, but got {}.",
            lamb2_view.len()
        )));
    }
    validate_positive("sigma2", sigma2)?;
    validate_positive("tau2", tau2)?;
    validate_positive("a_sigma2", a_sigma2)?;
    validate_positive("b_sigma2", b_sigma2)?;

    let x = DMatrix::from_row_slice(
        n,
        p,
        x_view
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("train_x must be a contiguous float64 array."))?,
    );
    let y = DVector::from_row_slice(
        y_view
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("train_y must be a contiguous float64 array."))?,
    );
    let mut state =
        SamplerState {
            weight: DVector::from_row_slice(weight_view.as_slice().ok_or_else(|| {
                PyValueError::new_err("weight must be a contiguous float64 array.")
            })?),
            sigma2,
            tau2,
            lamb2: DVector::from_row_slice(lamb2_view.as_slice().ok_or_else(|| {
                PyValueError::new_err("lamb2 must be a contiguous float64 array.")
            })?),
        };

    let xtx = x.transpose() * &x;
    let xty = x.transpose() * &y;
    let mut rng = StdRng::from_entropy();

    for _ in 0..num_mcs {
        let is_failed =
            markov_transition(&x, &y, &xtx, &xty, &mut state, a_sigma2, b_sigma2, &mut rng);
        if is_failed && !continue_after_failure {
            return Err(PyRuntimeError::new_err("Sampling failed."));
        }
    }

    let weight_out = state.weight.as_slice().to_vec().into_pyarray(py);
    let lamb2_out = state.lamb2.as_slice().to_vec().into_pyarray(py);
    Ok((weight_out, state.sigma2, state.tau2, lamb2_out))
}

struct SamplerState {
    weight: DVector<f64>,
    sigma2: f64,
    tau2: f64,
    lamb2: DVector<f64>,
}

fn validate_positive(name: &str, value: f64) -> PyResult<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!("{name} must be positive.")))
    }
}

#[allow(clippy::too_many_arguments)]
fn markov_transition(
    x: &DMatrix<f64>,
    y: &DVector<f64>,
    xtx: &DMatrix<f64>,
    xty: &DVector<f64>,
    state: &mut SamplerState,
    a_sigma2: f64,
    b_sigma2: f64,
    rng: &mut StdRng,
) -> bool {
    let mut is_failed = false;

    if let Some(tau2_new) = sample_tau2(&state.weight, state.sigma2, state.tau2, &state.lamb2, rng)
    {
        state.tau2 = tau2_new;
    }

    match sample_sigma2(x, y, state.tau2, &state.lamb2, a_sigma2, b_sigma2, rng) {
        Some(sigma2_new) => state.sigma2 = sigma2_new,
        None => is_failed = true,
    }

    if let Some(weight_new) =
        sample_beta(x, y, xtx, xty, state.sigma2, state.tau2, &state.lamb2, rng)
    {
        state.weight = weight_new;
    } else {
        is_failed = true;
    }

    match sample_lamb2(&state.weight, state.sigma2, state.tau2, &state.lamb2, rng) {
        Some(lamb2_new) => state.lamb2 = lamb2_new,
        None => is_failed = true,
    }

    is_failed
}

fn sample_beta(
    x: &DMatrix<f64>,
    y: &DVector<f64>,
    xtx: &DMatrix<f64>,
    xty: &DVector<f64>,
    sigma2: f64,
    tau2: f64,
    lamb2: &DVector<f64>,
    rng: &mut StdRng,
) -> Option<DVector<f64>> {
    if x.nrows() < x.ncols() {
        sample_beta_bcm(x, y, sigma2, tau2, lamb2, rng)
    } else {
        sample_beta_rue(xtx, xty, sigma2, tau2, lamb2, rng)
    }
}

fn sample_beta_bcm(
    x: &DMatrix<f64>,
    y: &DVector<f64>,
    sigma2: f64,
    tau2: f64,
    lamb2: &DVector<f64>,
    rng: &mut StdRng,
) -> Option<DVector<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let d = lamb2.map(|value| value * tau2);
    let xd = scale_columns(x, &d);
    let lhs = &xd * x.transpose() + DMatrix::<f64>::identity(n, n);

    let sigma = sigma2.sqrt();
    let u = DVector::from_iterator(
        p,
        d.iter()
            .map(|d_j| standard_normal(rng) * sigma * d_j.sqrt()),
    );
    let v = DVector::from_iterator(n, (0..n).map(|_| standard_normal(rng) * sigma));
    let rhs = y - x * &u - v;
    let sol = solve_spd_or_lu(&lhs, &rhs)?;
    Some(u + xd.transpose() * sol)
}

fn sample_beta_rue(
    xtx: &DMatrix<f64>,
    xty: &DVector<f64>,
    sigma2: f64,
    tau2: f64,
    lamb2: &DVector<f64>,
    rng: &mut StdRng,
) -> Option<DVector<f64>> {
    let p = xtx.nrows();
    let mut precision = xtx / sigma2;
    for j in 0..p {
        precision[(j, j)] += 1.0 / (lamb2[j] * tau2);
    }

    let cholesky = cholesky_with_jitter(precision)?;
    let x_ty_scaled = xty / sigma2;
    let mean = cholesky.solve(&x_ty_scaled);

    let z = DVector::from_iterator(p, (0..p).map(|_| standard_normal(rng)));
    let l = cholesky.l();
    let w = solve_upper_triangular_transpose_of_lower(&l, &z)?;
    Some(mean + w)
}

fn sample_sigma2(
    x: &DMatrix<f64>,
    y: &DVector<f64>,
    tau2: f64,
    lamb2: &DVector<f64>,
    a_sigma2: f64,
    b_sigma2: f64,
    rng: &mut StdRng,
) -> Option<f64> {
    let n = x.nrows();
    let concentration = a_sigma2 + n as f64 / 2.0;
    let d = lamb2.map(|value| value * tau2);
    let xd = scale_columns(x, &d);
    let lhs = &xd * x.transpose() + DMatrix::<f64>::identity(n, n);
    let sol = solve_spd_or_lu(&lhs, y)?;
    let rate = b_sigma2 + y.dot(&sol) / 2.0;
    sample_inverse_gamma(concentration, rate, rng)
}

fn sample_lamb2(
    beta: &DVector<f64>,
    sigma2: f64,
    tau2: f64,
    current_lamb2: &DVector<f64>,
    rng: &mut StdRng,
) -> Option<DVector<f64>> {
    let p = beta.len();
    let mut nu = DVector::zeros(p);
    for j in 0..p {
        let rate = 1.0 + 1.0 / current_lamb2[j].max(EPSILON);
        nu[j] = sample_inverse_gamma(1.0, rate, rng)?;
    }

    let mut lamb2 = DVector::zeros(p);
    for j in 0..p {
        let rate = 1.0 / nu[j] + beta[j].powi(2) / sigma2 / tau2 / 2.0;
        lamb2[j] = sample_inverse_gamma(1.0, rate, rng)?;
    }
    Some(lamb2)
}

fn sample_tau2(
    beta: &DVector<f64>,
    sigma2: f64,
    current_tau2: f64,
    lamb2: &DVector<f64>,
    rng: &mut StdRng,
) -> Option<f64> {
    let p = beta.len();
    let xi_rate = 1.0 + 1.0 / current_tau2.max(EPSILON);
    let xi = sample_inverse_gamma(1.0, xi_rate, rng)?;
    let weighted_beta_sum: f64 = beta
        .iter()
        .zip(lamb2.iter())
        .map(|(beta_j, lamb2_j)| beta_j.powi(2) / lamb2_j)
        .sum();
    let concentration = (p as f64 + 1.0) / 2.0;
    let rate = 1.0 / xi + weighted_beta_sum / sigma2 / 2.0;
    sample_inverse_gamma(concentration, rate, rng)
}

fn sample_inverse_gamma(concentration: f64, rate: f64, rng: &mut StdRng) -> Option<f64> {
    if !(concentration.is_finite() && concentration > 0.0 && rate.is_finite() && rate > 0.0) {
        return None;
    }
    let gamma = Gamma::new(concentration, 1.0 / rate).ok()?;
    let draw = gamma.sample(rng);
    if draw.is_finite() && draw > 0.0 {
        Some(1.0 / draw)
    } else {
        None
    }
}

fn standard_normal(rng: &mut StdRng) -> f64 {
    StandardNormal.sample(rng)
}

fn scale_columns(x: &DMatrix<f64>, scales: &DVector<f64>) -> DMatrix<f64> {
    let mut out = x.clone();
    for j in 0..x.ncols() {
        out.column_mut(j).scale_mut(scales[j]);
    }
    out
}

fn solve_spd_or_lu(matrix: &DMatrix<f64>, rhs: &DVector<f64>) -> Option<DVector<f64>> {
    if let Some(cholesky) = Cholesky::new(matrix.clone()) {
        return Some(cholesky.solve(rhs));
    }
    matrix.clone().lu().solve(rhs)
}

fn cholesky_with_jitter(mut matrix: DMatrix<f64>) -> Option<Cholesky<f64, nalgebra::Dyn>> {
    if let Some(cholesky) = Cholesky::new(matrix.clone()) {
        return Some(cholesky);
    }

    let scale = matrix
        .diagonal()
        .iter()
        .copied()
        .map(f64::abs)
        .fold(1.0, f64::max);
    for _ in 0..8 {
        for j in 0..matrix.nrows() {
            matrix[(j, j)] += scale * EPSILON;
        }
        if let Some(cholesky) = Cholesky::new(matrix.clone()) {
            return Some(cholesky);
        }
    }
    None
}

fn solve_upper_triangular_transpose_of_lower(
    lower: &DMatrix<f64>,
    rhs: &DVector<f64>,
) -> Option<DVector<f64>> {
    let n = lower.nrows();
    let mut x = DVector::zeros(n);
    for rev_i in 0..n {
        let i = n - 1 - rev_i;
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= lower[(j, i)] * x[j];
        }
        let diag = lower[(i, i)];
        if diag.abs() <= EPSILON {
            return None;
        }
        x[i] = sum / diag;
    }
    Some(x)
}

#[pymodule]
fn _rustpy(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(hello_from_rust, module)?)?;
    module.add_function(wrap_pyfunction!(horseshoe_gibbs_sample, module)?)?;
    Ok(())
}
