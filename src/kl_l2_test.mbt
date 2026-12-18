///|
fn scalar_kl(l2 : Double, limit~ : Int32 = 200) -> @nmf.NMF {
  let v = unwrap_matrix(@nmf.Matrix::new(1, 1, [1.0]))
  let m = @nmf.NMF::new(
    @nmf.NMFConfig::new(
      n_components=1,
      solver=MU,
      loss=KLDivergence,
      init=NNDSVD,
      l2_reg=l2,
      max_iter=limit,
    ),
  )
  ignore(unwrap_matrix(m.fit_transform(v)))
  m
}

///|
fn scalar_objective(m : @nmf.NMF, l2 : Double) -> Double {
  let w = unwrap_matrix(m.w()).to_array()[0]
  let h = unwrap_matrix(m.h()).to_array()[0]
  w * h - 1.0 - @math.ln(w * h) + 0.5 * l2 * (w * w + h * h)
}

///|
test "KL L2 scalar optimum and fixed-H stationarity at default tolerance" {
  let l2 = 2.502
  let m = scalar_kl(l2)
  assert_eq(m.converged(), Ok(true))
  let w = unwrap_matrix(m.w()).to_array()[0]
  let h = unwrap_matrix(m.h()).to_array()[0]
  let f = scalar_objective(m, l2)
  assert_true((unwrap_double(m.loss_value()) - f).abs() < 1.0e-12)
  // At fixed product, w²+h² >= 2wh, with equality at w=h.
  // Thus wh=1/(1+l2). The objective gap is quadratic in factor error.
  assert_true((f - @math.ln(1.0 + l2)).abs() < 1.0e-7)
  // Positive factors imply zero KKT gradients. Allow 5.0e-4 absolute
  // residual since default tol controls objective change, not gradients.
  assert_true(w > 0.0 && h > 0.0)
  assert_true((h - 1.0 / w + l2 * w).abs() < 5.0e-4)
  assert_true((w - 1.0 / h + l2 * h).abs() < 5.0e-4)
  let x = unwrap_matrix(@nmf.Matrix::new(1, 1, [3.0]))
  let u = unwrap_matrix(m.transform(x)).to_array()[0]
  assert_eq(unwrap_matrix(m.h()).to_array()[0], h)
  assert_true(u > 0.0 && (h - 3.0 / u + l2 * u).abs() < 1.0e-12)
}

///|
test "KL strong L2 descends from identical NNDSVD starts" {
  let mut prev = 10.0
  for limit in 1..<5 {
    let m = scalar_kl(10.0, limit~)
    let f = scalar_objective(m, 10.0)
    assert_true((unwrap_double(m.loss_value()) - f).abs() < 1.0e-12)
    assert_true(f <= prev + 1.0e-12)
    prev = f
  }
}
