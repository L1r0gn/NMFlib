// Whitebox tests for the MU-Frobenius solver: math correctness, numerical
// guards, honest convergence metadata.

///|
fn mu_v() -> Matrix {
  match Matrix::new(3, 2, [2.0, 1.0, 4.0, 2.0, 6.0, 3.0]) {
    Ok(m) => m
    Err(e) => abort("unexpected: \{e}")
  }
}

///|
fn unwrap_fit(r : Result[MuFit, NMFError]) -> MuFit {
  match r {
    Ok(f) => f
    Err(e) => abort("unexpected fit error: \{e}")
  }
}

///|
test "wb mu: convergence test is scale free" {
  // Low-magnitude objectives are judged relatively, never against an absolute
  // floor of 1: a 50% relative drop must not look converged at tol = 1e-4.
  assert_true(!converged_within(5.0e-9, 1.0e-8, 1.0e-16, 1.0e-4))
  assert_true(converged_within(1.0e-8 + 1.0e-15, 1.0e-8, 1.0e-16, 1.0e-4))
  // An objective at or below the rounding-noise level is converged even when
  // its relative change is large (exactly decomposable input decaying into the
  // noise floor).
  assert_true(converged_within(1.0e-18, 1.0e-17, 1.0e-16, 1.0e-4))
  // A change below the noise level is converged even if the objective is not.
  assert_true(converged_within(1.0, 1.0 + 1.0e-17, 1.0e-16, 1.0e-4))
  // Zero noise with a zero previous objective: any increase is not converged,
  // an unchanged objective is.
  assert_true(converged_within(0.0, 0.0, 0.0, 1.0e-4))
  assert_true(!converged_within(1.0e-12, 0.0, 0.0, 1.0e-4))
  // tol = 0 only accepts an unchanged objective.
  assert_true(!converged_within(1.0, 0.5, 1.0e-16, 0.0))
  assert_true(converged_within(0.5, 0.5, 1.0e-16, 0.0))
  // A subnormal objective is quantized to a few ulps, so an unchanged value
  // proves nothing: only a residual that underflowed to zero may be reported
  // as converged.
  assert_true(!converged_within(1.0e-320, 1.0e-320, 0.0, 1.0e-4))
  assert_true(!converged_within(1.0e-320, 1.0e-320, 0.0, 0.0))
  assert_true(converged_within(0.0, 1.0e-320, 0.0, 1.0e-4))
  assert_true(converged_within(0.0, 0.0, 0.0, 0.0))
}

///|
test "wb mu: rank-1 exact factorization is recovered" {
  // V = [1,2,3]ᵀ · [2,1], rank 1
  let v = mu_v()
  let fit = unwrap_fit(mu_frobenius_fit(v, 1, 500, 1.0e-10, 42UL, no_reg))
  assert_eq(fit.w.rows, 3)
  assert_eq(fit.w.cols, 1)
  assert_eq(fit.h.rows, 1)
  assert_eq(fit.h.cols, 2)
  assert_true(fit.loss_value < 1.0e-6)
  assert_true(fit.converged)
  assert_true(fit.n_iter >= 1 && fit.n_iter <= 500)
  for x in fit.w.data {
    assert_true(x >= 0.0)
    assert_true(!x.is_nan() && !x.is_inf())
  }
  for x in fit.h.data {
    assert_true(x >= 0.0)
    assert_true(!x.is_nan() && !x.is_inf())
  }
}

///|
test "wb mu: loss_value equals the true objective of returned factors" {
  let v = mu_v()
  let fit = unwrap_fit(mu_frobenius_fit(v, 1, 37, 1.0e-12, 7UL, no_reg))
  let f = match frobenius_objective(v, fit.w, fit.h) {
    Ok(f) => f
    Err(e) => abort("unexpected: \{e}")
  }
  assert_eq(fit.loss_value, f)
}

///|
test "wb mu: objective is non-increasing along the deterministic trajectory" {
  // Same seed => identical trajectory prefix, so longer runs must not end
  // with a larger objective (MU monotonicity, up to rounding noise).
  let v = match
    Matrix::new(4, 3, [
      1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 2.0, 9.0, 1.0,
    ]) {
    Ok(m) => m
    Err(e) => abort("unexpected: \{e}")
  }
  let mut prev = 1.0e300
  for budget in [1, 5, 20, 100] {
    let fit = unwrap_fit(mu_frobenius_fit(v, 2, budget, 1.0e-14, 11UL, no_reg))
    assert_true(fit.loss_value <= prev + 1.0e-9)
    prev = fit.loss_value
  }
}

///|
test "wb mu: all-zero V gives zero loss and finite non-negative factors" {
  let z = zeros_buf(3, 4)
  let fit = unwrap_fit(mu_frobenius_fit(z, 2, 50, 1.0e-4, 42UL, no_reg))
  assert_eq(fit.loss_value, 0.0)
  assert_true(fit.converged)
  assert_true(fit.n_iter >= 1 && fit.n_iter <= 50)
  for x in fit.w.data {
    assert_true(x >= 0.0)
    assert_true(!x.is_nan() && !x.is_inf())
  }
  for x in fit.h.data {
    assert_true(x >= 0.0)
    assert_true(!x.is_nan() && !x.is_inf())
  }
}

///|
test "wb mu: 1x1 matrix converges to the exact product" {
  let v = match Matrix::new(1, 1, [5.0]) {
    Ok(m) => m
    Err(e) => abort("unexpected: \{e}")
  }
  let fit = unwrap_fit(mu_frobenius_fit(v, 1, 200, 1.0e-12, 3UL, no_reg))
  assert_true(fit.loss_value < 1.0e-12)
  let wh = fit.w.data[0] * fit.h.data[0]
  assert_true((wh - 5.0).abs() < 1.0e-6)
}

///|
test "wb mu: max_iter exhaustion is reported honestly" {
  let v = match
    Matrix::new(4, 3, [
      1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 2.0, 9.0, 1.0,
    ]) {
    Ok(m) => m
    Err(e) => abort("unexpected: \{e}")
  }
  let fit = unwrap_fit(mu_frobenius_fit(v, 2, 1, 1.0e-12, 42UL, no_reg))
  assert_eq(fit.n_iter, 1)
  assert_true(!fit.converged)
  assert_true(fit.loss_value >= 0.0)
  assert_true(!fit.loss_value.is_nan() && !fit.loss_value.is_inf())
}

///|
test "wb mu: transform with fixed H reconstructs rank-1 data" {
  let v = mu_v()
  let fit = unwrap_fit(mu_frobenius_fit(v, 1, 500, 1.0e-10, 42UL, no_reg))
  // Transform the training data itself with H fixed.
  let w2 = match mu_frobenius_transform(v, fit.h, 500, 1.0e-10, 42UL, no_reg) {
    Ok(w) => w
    Err(e) => abort("unexpected: \{e}")
  }
  assert_eq(w2.rows, 3)
  assert_eq(w2.cols, 1)
  for x in w2.data {
    assert_true(x >= 0.0)
    assert_true(!x.is_nan() && !x.is_inf())
  }
  let f = match frobenius_objective(v, w2, fit.h) {
    Ok(f) => f
    Err(e) => abort("unexpected: \{e}")
  }
  assert_true(f < 1.0e-6)
}

///|
test "wb mu: transform of all-zero rows stays finite" {
  let z = zeros_buf(2, 2)
  let h = match Matrix::new(1, 2, [1.0, 2.0]) {
    Ok(m) => m
    Err(e) => abort("unexpected: \{e}")
  }
  let w = match mu_frobenius_transform(z, h, 20, 1.0e-4, 1UL, no_reg) {
    Ok(w) => w
    Err(e) => abort("unexpected: \{e}")
  }
  for x in w.data {
    assert_true(x >= 0.0)
    assert_true(!x.is_nan() && !x.is_inf())
  }
}

///|
test "MU multiply-divide protects both ends of the exponent range" {
  for
    (a, b, d, want) in [
      (1.0e-200, 1.0e-180, 1.0e-150, 1.0e-230),
      (1.0e200, 1.0e180, 1.0e150, 1.0e230),
      (1.0e-200, 1.0e-110, 1.0e-300, 1.0e-10),
      (1.0e-300, 1.0e200, 1.0e-150, 1.0e50),
    ] {
    assert_true((mu_mul_div(a, b, d) / want - 1.0).abs() < 1.0e-14)
    assert_true((mu_mul_div(b, a, d) / want - 1.0).abs() < 1.0e-14)
  }
  assert_eq(mu_mul_div(0.0, 1.0, 1.0e-300), 0.0)
}
