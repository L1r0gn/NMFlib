///|
/// NMF solver selection. MU supports both Frobenius and KL losses; CD supports
/// only Frobenius (CD + KL is rejected at validation time).
#warnings("-unused_constructor")
pub(all) enum Solver {
  MU
  CD
}

///|
/// Loss function selection. `KLDivergence` uses the generalized KL objective
/// with MU; CD + KL is rejected. `Frobenius` remains the default.
#warnings("-unused_constructor")
pub(all) enum Loss {
  Frobenius
  KLDivergence
}

///|
/// Initialization selection. `NNDSVD` and `NNDSVDa` are deterministic
/// (seed-independent); `NNDSVDa` additionally replaces exact zeros in W/H
/// with the global mean of V.
#warnings("-unused_constructor")
pub(all) enum Init {
  Random
  NNDSVD
  NNDSVDa
}

///|
/// Training configuration. Construct with `NMFConfig::new`; validation
/// happens at `fit` time so illegal values surface as `Err`, never as
/// silently repaired parameters.
///
/// `l1_reg`/`l2_reg` add
/// `l1_reg·(ΣW + ΣH) + (l2_reg/2)·(‖W‖²_F + ‖H‖²_F)` to the optimization
/// objective (the L1 part is the L1 norm because both factors are
/// non-negative). Both default to 0.0, which reproduces the unregularized
/// objective and update rules exactly; negative, NaN, and infinite values are
/// rejected with `InvalidConfig` at `fit` time.
pub struct NMFConfig {
  n_components : Int32
  solver : Solver
  loss : Loss
  init : Init
  max_iter : Int32
  tol : Double
  seed : UInt64
  l1_reg : Double
  l2_reg : Double
}

///|
/// Configuration with sklearn-style defaults: MU / Frobenius / Random,
/// max_iter=200, tol=1e-4, seed=42, no regularization (l1_reg = l2_reg = 0).
pub fn NMFConfig::new(
  n_components~ : Int32,
  solver~ : Solver = MU,
  loss~ : Loss = Frobenius,
  init~ : Init = Random,
  max_iter~ : Int32 = 200,
  tol~ : Double = 1.0e-4,
  seed~ : UInt64 = 42UL,
  l1_reg~ : Double = 0.0,
  l2_reg~ : Double = 0.0,
) -> NMFConfig {
  { n_components, solver, loss, init, max_iter, tol, seed, l1_reg, l2_reg, }
}

///|
/// Validates configuration. Unsupported solver/loss combinations and illegal
/// regularization strengths are rejected explicitly; nothing is silently
/// substituted or clamped to zero. All `Init` variants are supported.
fn validate_config(c : NMFConfig) -> Result[Unit, NMFError] {
  if c.solver is CD && c.loss is KLDivergence {
    return Err(InvalidConfig("unsupported combination: CD solver with KL loss"))
  }
  if c.max_iter < 1 {
    return Err(InvalidConfig("max_iter must be >= 1, got \{c.max_iter}"))
  }
  if c.tol < 0.0 || c.tol.is_nan() || c.tol.is_inf() {
    return Err(InvalidConfig("tol must be finite and >= 0, got \{c.tol}"))
  }
  if c.l1_reg < 0.0 || c.l1_reg.is_nan() || c.l1_reg.is_inf() {
    return Err(InvalidConfig("l1_reg must be finite and >= 0, got \{c.l1_reg}"))
  }
  if c.l2_reg < 0.0 || c.l2_reg.is_nan() || c.l2_reg.is_inf() {
    return Err(InvalidConfig("l2_reg must be finite and >= 0, got \{c.l2_reg}"))
  }
  if c.n_components < 1 {
    return Err(InvalidRank(c.n_components))
  }
  Ok(())
}

///|
/// Successful training state, kept separate from configuration and from the
/// mutable model handle.
struct Fitted {
  w : Matrix
  h : Matrix
  n_iter : Int32
  loss_value : Double
  converged : Bool
}

///|
/// NMF model handle: configuration plus an optional fitted state.
///
/// `NMF::new(config)` creates an untrained model; `fit` trains it. Any
/// model-dependent call before a successful fit returns `Err(NotFitted)`.
/// A failed fit resets the model to the untrained state (no half-fitted
/// results are ever exposed).
pub struct NMF {
  config : NMFConfig
  mut fitted : Fitted?
}

///|
/// Creates an untrained model with the given configuration.
pub fn NMF::new(config : NMFConfig) -> NMF {
  { config, fitted: None, }
}

///|
/// Fits `V ≈ W·H` with the configured solver/loss/init.
///
/// Validation: configuration legality (including `l1_reg`/`l2_reg` being
/// finite and non-negative), non-empty V, non-negative entries
/// (`NegativeEntry(i, j)`), and `1 <= k <= min(rows, cols)` (`InvalidRank`).
/// On success the model exposes W, H, and training metadata; on any error
/// the model is left untrained.
pub fn NMF::fit(self : NMF, v : Matrix) -> Result[Unit, NMFError] {
  self.fitted = None
  match validate_config(self.config) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  if v.rows == 0 || v.cols == 0 {
    return Err(InvalidMatrixShape("V must be non-empty for fitting"))
  }
  for i in 0..<v.rows {
    for j in 0..<v.cols {
      if v.data[i * v.cols + j] < 0.0 {
        return Err(NegativeEntry(i, j))
      }
    }
  }
  let k = self.config.n_components
  let max_k = if v.rows < v.cols { v.rows } else { v.cols }
  if k > max_k {
    return Err(InvalidRank(k))
  }
  let reg : Reg = { l1: self.config.l1_reg, l2: self.config.l2_reg, }
  let result = match self.config.init {
    Random =>
      match self.config.solver {
        MU =>
          match self.config.loss {
            Frobenius =>
              mu_fit_summary(
                mu_frobenius_fit(
                  v,
                  k,
                  self.config.max_iter,
                  self.config.tol,
                  self.config.seed,
                  reg,
                ),
              )
            KLDivergence =>
              mu_fit_summary(
                mu_kl_fit(
                  v,
                  k,
                  self.config.max_iter,
                  self.config.tol,
                  self.config.seed,
                  reg,
                ),
              )
          }
        CD =>
          match self.config.loss {
            Frobenius =>
              cd_fit_summary(
                cd_frobenius_fit(
                  v,
                  k,
                  self.config.max_iter,
                  self.config.tol,
                  self.config.seed,
                  reg,
                ),
              )
            KLDivergence =>
              Err(
                InvalidConfig("unsupported combination: CD solver with KL loss"),
              )
          }
      }
    NNDSVD =>
      // Standard NNDSVD is deterministic and does not use NMFConfig.seed.
      match nndsvd_init(v, k) {
        Ok(pair) => {
          let (w0, h0) = pair
          fit_from_initial(
            v,
            w0,
            h0,
            self.config.solver,
            self.config.loss,
            self.config.max_iter,
            self.config.tol,
            reg,
          )
        }
        Err(e) => Err(e)
      }
    NNDSVDa =>
      // NNDSVDa reuses standard NNDSVD and fills its exact zeros with mean(V).
      match nndsvda_init(v, k) {
        Ok(pair) => {
          let (w0, h0) = pair
          fit_from_initial(
            v,
            w0,
            h0,
            self.config.solver,
            self.config.loss,
            self.config.max_iter,
            self.config.tol,
            reg,
          )
        }
        Err(e) => Err(e)
      }
  }
  let (w, h, n_iter, loss_value, converged) = match result {
    Ok(r) => r
    Err(e) => return Err(e)
  }
  self.fitted = Some({ w, h, n_iter, loss_value, converged, })
  Ok(())
}

///|
/// Runs the selected solver from already-initialized non-negative factors.
fn fit_from_initial(
  v : Matrix,
  w : Matrix,
  h : Matrix,
  solver : Solver,
  loss : Loss,
  max_iter : Int32,
  tol : Double,
  reg : Reg,
) -> Result[(Matrix, Matrix, Int32, Double, Bool), NMFError] {
  match solver {
    MU =>
      match loss {
        Frobenius =>
          mu_fit_summary(mu_frobenius_fit_from(v, w, h, max_iter, tol, reg))
        KLDivergence =>
          mu_fit_summary(mu_kl_fit_from(v, w, h, max_iter, tol, reg))
      }
    CD =>
      match loss {
        Frobenius =>
          cd_fit_summary(cd_frobenius_fit_from(v, w, h, max_iter, tol, reg))
        KLDivergence =>
          Err(InvalidConfig("unsupported combination: CD solver with KL loss"))
      }
  }
}

///|
/// Converts a MU fit result to the uniform tuple used by `NMF::fit`.
fn mu_fit_summary(
  r : Result[MuFit, NMFError],
) -> Result[(Matrix, Matrix, Int32, Double, Bool), NMFError] {
  match r {
    Ok(x) => Ok((x.w, x.h, x.n_iter, x.loss_value, x.converged))
    Err(e) => Err(e)
  }
}

///|
/// Converts a CD fit result to the uniform tuple used by `NMF::fit`.
fn cd_fit_summary(
  r : Result[CdFit, NMFError],
) -> Result[(Matrix, Matrix, Int32, Double, Bool), NMFError] {
  match r {
    Ok(x) => Ok((x.w, x.h, x.n_iter, x.loss_value, x.converged))
    Err(e) => Err(e)
  }
}

///|
/// Fits and returns the training coefficients W (n×k) in one call.
pub fn NMF::fit_transform(self : NMF, v : Matrix) -> Result[Matrix, NMFError] {
  match self.fit(v) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  self.w()
}

///|
/// Solves `X ≈ W·H` for new data X with H fixed from training, using the
/// same solver/loss/iteration settings and the same regularization strengths.
/// Regularization applies only to the W being solved for; the learned H is
/// never modified. X must be non-negative and have the same column count as
/// the training data.
///
/// For Frobenius, columns with zero support in H add a constant to the
/// objective. They do not affect initialization or stopping.
/// With KL divergence, if an entire column of H is zero, every W reconstructs
/// that feature as zero. A positive entry in the corresponding column of X
/// makes the strict KL loss infinite, so `transform` returns `NumericalError`.
/// In topic modeling, build the vocabulary from the training corpus alone.
/// At inference time, count out-of-vocabulary tokens but omit them from X.
pub fn NMF::transform(self : NMF, x : Matrix) -> Result[Matrix, NMFError] {
  let f = match self.fitted {
    Some(f) => f
    None => return Err(NotFitted)
  }
  if x.cols != f.h.cols {
    return Err(
      DimensionMismatch(
        "transform: x has \{x.cols} columns, model expects \{f.h.cols}",
      ),
    )
  }
  if x.rows == 0 {
    return Err(InvalidMatrixShape("transform: x must have at least one row"))
  }
  for i in 0..<x.rows {
    for j in 0..<x.cols {
      if x.data[i * x.cols + j] < 0.0 {
        return Err(NegativeEntry(i, j))
      }
    }
  }
  // Each sample has an independent objective. A shared seed and a local
  // scale and stopping test make results independent of batch order/size.
  let h = f.h
  let gram = match self.config.loss {
    Frobenius => Some(transform_gram(h))
    KLDivergence => None
  }
  // Zero columns of H contribute only a constant to squared error.
  // Remove it before initialization, scaling and convergence checks.
  // KL must still reject positive observations without support.
  let unsupported = []
  if self.config.loss is Frobenius {
    for j in 0..<h.cols {
      let mut supported = false
      for p in 0..<h.rows {
        if h.data[p * h.cols + j] > 0.0 {
          supported = true
          break
        }
      }
      if !supported {
        unsupported.push(j)
      }
    }
  }
  if x.rows == 1 && unsupported.length() == 0 {
    return self.transform_row(x, h, gram)
  }
  let result = zeros_buf(x.rows, h.rows)
  let row = zeros_buf(1, x.cols)
  for i in 0..<x.rows {
    for j in 0..<x.cols {
      row.data[j] = x.data[i * x.cols + j]
    }
    for j in unsupported {
      row.data[j] = 0.0
    }
    match self.transform_row(row, h, gram) {
      Err(e) => return Err(e)
      Ok(w) =>
        for p in 0..<h.rows {
          result.data[i * h.rows + p] = w.data[p]
        }
    }
  }
  Ok(result)
}

///|
fn transform_gram(h : Matrix) -> Matrix {
  let gram = zeros_buf(h.rows, h.rows)
  matmul_a_bt_into(h, h, gram)
  gram
}

///|
fn NMF::transform_row(
  self : NMF,
  x : Matrix,
  h : Matrix,
  gram : Matrix?,
) -> Result[Matrix, NMFError] {
  let reg : Reg = { l1: self.config.l1_reg, l2: self.config.l2_reg, }
  if self.config.loss is Frobenius {
    let mut scale = 0.0
    for value in x.data {
      if value > scale {
        scale = value
      }
    }
    if scale > 0.0 && scale * scale < min_normal {
      // With fixed H, substitute X=sY, W=sU and divide by s².
      // L2 is unchanged, while the L1 coefficient becomes l1/s.
      let normalized = x.clone()
      for i in 0..<x.cols {
        normalized.data[i] /= scale
      }
      let scaled : Reg = { l1: reg.l1 / scale, l2: reg.l2, }
      if scaled.l1.is_inf() {
        // The normalized L1 threshold dominates every finite cross term.
        return Ok(zeros_buf(1, h.rows))
      }
      match self.solve_row(normalized, h, gram, scaled) {
        Err(e) => return Err(e)
        Ok(w) => {
          for i in 0..<w.cols {
            w.data[i] *= scale
          }
          return Ok(w)
        }
      }
    }
  }
  self.solve_row(x, h, gram, reg)
}

///|
fn NMF::solve_row(
  self : NMF,
  x : Matrix,
  h : Matrix,
  gram : Matrix?,
  reg : Reg,
) -> Result[Matrix, NMFError] {
  match self.config.solver {
    MU =>
      match self.config.loss {
        Frobenius =>
          mu_frobenius_transform(
            x,
            h,
            self.config.max_iter,
            self.config.tol,
            self.config.seed,
            reg,
            gram?,
          )
        KLDivergence =>
          mu_kl_transform(
            x,
            h,
            self.config.max_iter,
            self.config.tol,
            self.config.seed,
            reg,
          )
      }
    CD =>
      match self.config.loss {
        Frobenius =>
          cd_frobenius_transform(
            x,
            h,
            self.config.max_iter,
            self.config.tol,
            self.config.seed,
            reg,
            gram?,
          )
        KLDivergence =>
          Err(InvalidConfig("unsupported combination: CD solver with KL loss"))
      }
  }
}

///|
/// Reconstructs `W·H` from coefficients W (m×k). W's column count must equal
/// the model rank.
pub fn NMF::inverse_transform(
  self : NMF,
  w : Matrix,
) -> Result[Matrix, NMFError] {
  let f = match self.fitted {
    Some(f) => f
    None => return Err(NotFitted)
  }
  if w.cols != f.h.rows {
    return Err(
      DimensionMismatch(
        "inverse_transform: w has \{w.cols} columns, model rank is \{f.h.rows}",
      ),
    )
  }
  matmul(w, f.h)
}

///|
/// Reconstruction error `‖V − WH‖_F` (Frobenius norm, sklearn semantics).
/// Always the norm, regardless of the training loss **and regardless of
/// regularization**: the L1/L2 penalty is part of the optimization objective
/// reported by `loss_value`, never of this public reconstruction metric.
/// When the squared objective is representable, unregularized Frobenius
/// training gives `sqrt(2 * loss_value)`;
/// with `l1_reg`/`l2_reg` nonzero, `loss_value` additionally contains the
/// penalty, so that identity no longer holds. V must have the training
/// dimensions.
pub fn NMF::reconstruction_error(
  self : NMF,
  v : Matrix,
) -> Result[Double, NMFError] {
  let f = match self.fitted {
    Some(f) => f
    None => return Err(NotFitted)
  }
  if v.rows != f.w.rows || v.cols != f.h.cols {
    return Err(
      DimensionMismatch(
        "reconstruction_error: v is \{v.rows}x\{v.cols}, training data was \{f.w.rows}x\{f.h.cols}",
      ),
    )
  }
  let wh = zeros_buf(v.rows, v.cols)
  matmul_into(f.w, f.h, wh)
  // Reuse the private product buffer for residuals, without squaring them.
  for i in 0..<wh.data.length() {
    wh.data[i] = v.data[i] - wh.data[i]
  }
  frobenius_norm(wh)
}

///|
/// Basis matrix W (n×k), as a defensive copy. `NotFitted` before training.
pub fn NMF::w(self : NMF) -> Result[Matrix, NMFError] {
  match self.fitted {
    Some(f) => Ok(f.w.clone())
    None => Err(NotFitted)
  }
}

///|
/// Component matrix H (k×d), as a defensive copy. `NotFitted` before training.
pub fn NMF::h(self : NMF) -> Result[Matrix, NMFError] {
  match self.fitted {
    Some(f) => Ok(f.h.clone())
    None => Err(NotFitted)
  }
}

///|
/// Number of solver iterations actually executed. `NotFitted` before training.
pub fn NMF::n_iter(self : NMF) -> Result[Int32, NMFError] {
  match self.fitted {
    Some(f) => Ok(f.n_iter)
    None => Err(NotFitted)
  }
}

///|
/// Final true objective value, including regularization when enabled:
///
/// - Frobenius: `½‖V − WH‖²_F + l1_reg·(ΣW+ΣH) + (l2_reg/2)·(‖W‖²_F+‖H‖²_F)`
/// - KL: `D_KL(V‖WH) + l1_reg·(ΣW+ΣH) + (l2_reg/2)·(‖W‖²_F+‖H‖²_F)`
///
/// With both strengths zero this is exactly the pre-T12 unregularized
/// objective. `NotFitted` before training.
pub fn NMF::loss_value(self : NMF) -> Result[Double, NMFError] {
  match self.fitted {
    Some(f) => Ok(f.loss_value)
    None => Err(NotFitted)
  }
}

///|
/// Whether the relative-objective-change criterion was met. False when
/// max_iter was exhausted without convergence. `NotFitted` before training.
pub fn NMF::converged(self : NMF) -> Result[Bool, NMFError] {
  match self.fitted {
    Some(f) => Ok(f.converged)
    None => Err(NotFitted)
  }
}
