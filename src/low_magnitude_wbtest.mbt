// Regression tests for the low-magnitude defect found in acceptance review:
// an exactly decomposable rank-one matrix with small entries was reconstructed
// as (near) zero and still reported as converged.
//
// Two independent causes, both fixed in v0.1.1:
//   1. MU-Frobenius floored every update denominator at an absolute 1e-10, so
//      for ‖V‖ ≲ 1e-8 the true denominators fell below the floor and both
//      factors decayed to zero;
//   2. the convergence test divided the objective change by max(1, |F_prev|),
//      so any objective below 1 looked converged after one iteration — this
//      one affected MU, CD, KL and every transform path.

///|
fn lowmag_v(scale : Double) -> Matrix {
  // V = [1,2,3]ᵀ · [2,1] · scale: exact rank one, all entries positive.
  match
    Matrix::new(3, 2, [
      2.0 * scale,
      1.0 * scale,
      4.0 * scale,
      2.0 * scale,
      6.0 * scale,
      3.0 * scale,
    ]) {
    Ok(m) => m
    Err(e) => abort("unexpected: \{e}")
  }
}

///|
/// Relative reconstruction error `‖V − WH‖_F / ‖V‖_F`, computed after scaling
/// by `max|V|` so the squares cannot underflow at small magnitudes.
fn lowmag_rel_error(v : Matrix, w : Matrix, h : Matrix) -> Double {
  let wh = match matmul(w, h) {
    Ok(m) => m
    Err(e) => abort("unexpected: \{e}")
  }
  let mut vmax = 0.0
  for x in v.data {
    if x.abs() > vmax {
      vmax = x.abs()
    }
  }
  if vmax == 0.0 {
    return 0.0
  }
  let mut num = 0.0
  let mut den = 0.0
  for idx in 0..<v.data.length() {
    let d = (v.data[idx] - wh.data[idx]) / vmax
    let x = v.data[idx] / vmax
    num = num + d * d
    den = den + x * x
  }
  (num / den).sqrt()
}

///|
fn lowmag_unwrap_double(r : Result[Double, NMFError]) -> Double {
  match r {
    Ok(x) => x
    Err(e) => abort("unexpected: \{e}")
  }
}

///|
fn lowmag_unwrap_matrix(r : Result[Matrix, NMFError]) -> Matrix {
  match r {
    Ok(m) => m
    Err(e) => abort("unexpected: \{e}")
  }
}

///|
fn lowmag_unwrap_bool(r : Result[Bool, NMFError]) -> Bool {
  match r {
    Ok(x) => x
    Err(e) => abort("unexpected: \{e}")
  }
}

///|
fn lowmag_factors(
  model : NMF,
) -> Result[(Matrix, Matrix, Bool, Int32), NMFError] {
  match model.w() {
    Err(e) => Err(e)
    Ok(w) =>
      match model.h() {
        Err(e) => Err(e)
        Ok(h) =>
          match model.converged() {
            Err(e) => Err(e)
            Ok(c) =>
              match model.n_iter() {
                Err(e) => Err(e)
                Ok(n) => Ok((w, h, c, n))
              }
          }
      }
  }
}

///|
test "low magnitude: exactly decomposable rank-one data is factorized" {
  for scale in [1.0e-3, 1.0e-6, 1.0e-8, 1.0e-10, 1.0e-12] {
    let v = lowmag_v(scale)
    for solver in [Solver::MU, Solver::CD] {
      for init in [Init::Random, Init::NNDSVD, Init::NNDSVDa] {
        let model = NMF::new(
          NMFConfig::new(
            n_components=1,
            solver~,
            init~,
            max_iter=200,
            tol=1.0e-4,
            seed=42UL,
          ),
        )
        assert_eq(model.fit(v), Ok(()))
        let (w, h, converged, n_iter) = match lowmag_factors(model) {
          Ok(x) => x
          Err(e) => abort("unexpected: \{e}")
        }
        let rel = lowmag_rel_error(v, w, h)
        assert_true(rel < 1.0e-8)
        assert_true(converged)
        assert_true(n_iter >= 1 && n_iter <= 200)
      }
    }
    // KL only supports MU, and structural zeros from NNDSVD are rejected by
    // the documented infinite-KL rule, so Random is the covered combination.
    let kl = NMF::new(
      NMFConfig::new(
        n_components=1,
        loss=Loss::KLDivergence,
        max_iter=200,
        tol=1.0e-4,
        seed=42UL,
      ),
    )
    assert_eq(kl.fit(v), Ok(()))
    let (w, h, converged, _) = match lowmag_factors(kl) {
      Ok(x) => x
      Err(e) => abort("unexpected: \{e}")
    }
    assert_true(lowmag_rel_error(v, w, h) < 1.0e-8)
    assert_true(converged)
  }
}

///|
test "low magnitude: convergence verdict is scale invariant" {
  // k=2 on full-rank data needs many iterations; the reachable reconstruction
  // quality must not depend on the magnitude of V.
  for solver in [Solver::MU, Solver::CD] {
    let mut reference = -1.0
    for scale in [1.0e-1, 1.0e-6, 1.0e-8] {
      let v = match
        Matrix::new(4, 3, [
          1.0 * scale,
          2.0 * scale,
          3.0 * scale,
          4.0 * scale,
          5.0 * scale,
          6.0 * scale,
          7.0 * scale,
          8.0 * scale,
          10.0 * scale,
          2.0 * scale,
          9.0 * scale,
          1.0 * scale,
        ]) {
        Ok(m) => m
        Err(e) => abort("unexpected: \{e}")
      }
      let model = NMF::new(
        NMFConfig::new(
          n_components=2,
          solver~,
          max_iter=200,
          tol=1.0e-4,
          seed=42UL,
        ),
      )
      assert_eq(model.fit(v), Ok(()))
      let (w, h, converged, _) = match lowmag_factors(model) {
        Ok(x) => x
        Err(e) => abort("unexpected: \{e}")
      }
      let rel = lowmag_rel_error(v, w, h)
      // A fit that stops after one iteration on low-magnitude data leaves this
      // at ~0.31 instead of ~0.04.
      assert_true(rel < 0.06)
      assert_true(converged)
      if reference < 0.0 {
        reference = rel
      } else {
        assert_true((rel - reference).abs() < 1.0e-6)
      }
    }
  }
}

///|
test "low magnitude: transform reconstructs the training data" {
  for scale in [1.0e-3, 1.0e-8, 1.0e-12] {
    let v = lowmag_v(scale)
    for solver in [Solver::MU, Solver::CD] {
      let model = NMF::new(
        NMFConfig::new(n_components=1, solver~, max_iter=200, seed=42UL),
      )
      assert_eq(model.fit(v), Ok(()))
      let w2 = lowmag_unwrap_matrix(model.transform(v))
      let h = lowmag_unwrap_matrix(model.h())
      assert_true(lowmag_rel_error(v, w2, h) < 1.0e-8)
    }
  }
}

///|
test "low magnitude: reconstruction_error stays consistent with the factors" {
  let v = lowmag_v(1.0e-8)
  let model = NMF::new(NMFConfig::new(n_components=1, max_iter=200, seed=42UL))
  assert_eq(model.fit(v), Ok(()))
  let w = lowmag_unwrap_matrix(model.w())
  let h = lowmag_unwrap_matrix(model.h())
  let err = lowmag_unwrap_double(model.reconstruction_error(v))
  let v_norm = lowmag_unwrap_double(frobenius_norm(v))
  assert_true(err / v_norm < 1.0e-8)
  // The reported norm must describe the returned factors, not a zero fit.
  let mut s = 0.0
  let wh = lowmag_unwrap_matrix(matmul(w, h))
  for idx in 0..<v.data.length() {
    let d = v.data[idx] - wh.data[idx]
    s = s + d * d
  }
  assert_true((err - s.sqrt()).abs() <= 1.0e-9 * (1.0 + err))
}

///|
test "low magnitude: data below the representable range is an error, not a zero fit" {
  // `‖V‖²_F` must stay a normal double. Below that range the objective is
  // quantized to a handful of ulps, so a zero ΔF would claim convergence for a
  // fit that is still improving, and every denominator collapses towards zero.
  // For this 3×2 matrix `‖V‖²_F = 70·scale²`, so the boundary sits between
  // 1e-155 (7e-309, subnormal) and 1e-154 (7e-307, normal).
  let v_ok = lowmag_v(1.0e-154)
  for solver in [Solver::MU, Solver::CD] {
    let model = NMF::new(
      NMFConfig::new(n_components=1, solver~, max_iter=200, seed=42UL),
    )
    assert_eq(model.fit(v_ok), Ok(()))
    let (w, h, _, _) = match lowmag_factors(model) {
      Ok(x) => x
      Err(e) => abort("unexpected: \{e}")
    }
    assert_true(lowmag_rel_error(v_ok, w, h) < 1.0e-8)
  }
  for scale in [1.0e-155, 1.0e-160, 1.0e-200] {
    let v = lowmag_v(scale)
    for solver in [Solver::MU, Solver::CD] {
      let model = NMF::new(NMFConfig::new(n_components=1, solver~, seed=42UL))
      assert_true(model.fit(v) is Err(NumericalError(_)))
      assert_true(model.w() is Err(NotFitted))
      assert_true(model.converged() is Err(NotFitted))
    }
  }
  // An all-zero matrix has no magnitude to represent and stays legal.
  let z = lowmag_unwrap_matrix(Matrix::zeros(3, 2))
  let zero_model = NMF::new(NMFConfig::new(n_components=1, seed=42UL))
  assert_eq(zero_model.fit(z), Ok(()))
  assert_eq(zero_model.loss_value(), Ok(0.0))
  assert_true(lowmag_unwrap_bool(zero_model.converged()))
}
