///|
test "regularized transform is independent of batch composition and row order" {
  let v = @nmf.Matrix::new(3, 3, [1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]).unwrap()
  for
    (solver, loss) in [
      (@nmf.CD, @nmf.Frobenius),
      (@nmf.MU, @nmf.Frobenius),
      (@nmf.MU, @nmf.KLDivergence),
    ] {
    let model = @nmf.NMF::new(
      @nmf.NMFConfig::new(n_components=2, solver~, loss~, l2_reg=0.1),
    )
    assert_eq(model.fit(v), Ok(()))
    let h = model.h().unwrap().to_array()
    for scale in [1.0e-5, 1.0e-8] {
      let x = @nmf.Matrix::new(1, 3, Array::makei(3, fn(j) { scale * h[j] })).unwrap()
      let batch = @nmf.Matrix::new(
        3,
        3,
        Array::makei(9, fn(j) {
          if j >= 3 && j < 6 {
            h[j - 3] + h[j]
          } else {
            x.get(0, j % 3).unwrap()
          }
        }),
      ).unwrap()
      let w = model.transform(x).unwrap()
      let y = model.inverse_transform(w).unwrap().to_array()
      let mut err = 0.0
      let mut norm = 0.0
      for j in 0..<3 {
        let diff = y[j] / scale - h[j]
        err += diff * diff
        norm += h[j] * h[j]
      }
      assert_true((err / norm).sqrt() < 0.08)
      if loss is @nmf.Frobenius {
        // Twice the W-only objective divided by scale². [scale,0] gives 0.1.
        for value in w.to_array() {
          err += 0.1 * (value / scale) * (value / scale)
        }
        assert_true(err <= 0.1)
      }
      let wb = model.transform(batch).unwrap().to_array()
      for j in 0..<2 {
        assert_eq(wb[j], w.get(0, j).unwrap())
        assert_eq(wb[4 + j], w.get(0, j).unwrap())
      }
    }
    assert_eq(model.h().unwrap().to_array(), h)
  }
}

///|
test "CD preserves tiny rows and columns of an exact rank-one matrix" {
  for data in [[1.0, 2.0, 1.0e-20, 2.0e-20], [1.0, 1.0e-20, 2.0, 2.0e-20]] {
    let v = @nmf.Matrix::new(2, 2, data).unwrap()
    let model = @nmf.NMF::new(
      @nmf.NMFConfig::new(n_components=1, solver=@nmf.CD),
    )
    let w = model.fit_transform(v).unwrap()
    assert_eq(model.converged(), Ok(true))
    for coeff in [w, model.transform(v).unwrap()] {
      let y = model.inverse_transform(coeff).unwrap().to_array()
      for j in 0..<4 {
        assert_true((y[j] / data[j] - 1.0).abs() < 1.0e-12)
      }
    }
  }
}

///|
test "KL remains positive and accurate on either side of equality" {
  for x in [1.0e-100, 1.0, 1.0e6, 1.0e100] {
    for delta in [-1.0e-8, 1.0e-8] {
      let y = x * (1.0 + delta)
      let r = (y - x) / x
      let d = @nmf.kl_divergence(
        @nmf.Matrix::new(1, 1, [x]).unwrap(),
        @nmf.Matrix::new(1, 1, [y]).unwrap(),
      ).unwrap()
      assert_true((d / x / (r * r) - (0.5 - r / 3.0)).abs() < 1.0e-14)
    }
  }
}

///|
test "KL rank-one fit and prediction succeed across scales" {
  for s in [1.0e4, 1.0e5, 1.0e50, 1.0e100, 1.0e150] {
    let v = @nmf.Matrix::new(3, 2, [
      2.0 * s,
      s,
      4.0 * s,
      2.0 * s,
      6.0 * s,
      3.0 * s,
    ]).unwrap()
    let model = @nmf.NMF::new(
      @nmf.NMFConfig::new(n_components=1, loss=@nmf.KLDivergence),
    )
    assert_eq(model.fit(v), Ok(()))
    for w in [model.w().unwrap(), model.transform(v).unwrap()] {
      let y = model.inverse_transform(w).unwrap().to_array()
      for j in 0..<6 {
        assert_true((y[j] / v.get(j / 2, j % 2).unwrap() - 1.0).abs() < 1.0e-12)
      }
    }
  }
}

///|
test "MU preserves extreme mixed-scale rows and columns in fit and transform" {
  for
    data in [
      [1.0e-150, 2.0e-150, 1.0e-185, 2.0e-185],
      [1.0e-150, 1.0e-185, 2.0e-150, 2.0e-185],
    ] {
    let v = @nmf.Matrix::new(2, 2, data).unwrap()
    for seed in [0UL, 42UL, 99UL] {
      let m = @nmf.NMF::new(@nmf.NMFConfig::new(n_components=1, seed~))
      let w = m.fit_transform(v).unwrap()
      let y = m.inverse_transform(w).unwrap().to_array()
      for j in 0..<4 {
        assert_true((y[j] / data[j] - 1.0).abs() < 1.0e-12)
      }
      let z = m.inverse_transform(m.transform(v).unwrap()).unwrap().to_array()
      for j in 0..<4 {
        assert_true((z[j] / data[j] - 1.0).abs() < 1.0e-12)
      }
    }
  }
}

///|
test "Frobenius norm handles representable norms with unrepresentable squares" {
  for s in [1.0e-300, 1.0e-200, 1.0e200, 1.0e300] {
    let a = @nmf.Matrix::new(1, 2, [-3.0 * s, 4.0 * s]).unwrap()
    assert_true((@nmf.frobenius_norm(a).unwrap() / s - 5.0).abs() < 1.0e-12)
  }
}

///|
test "reconstruction error stays nonzero when the squared residual underflows" {
  let m = @nmf.NMF::new(
    @nmf.NMFConfig::new(n_components=1, loss=@nmf.KLDivergence),
  )
  assert_eq(m.fit(@nmf.Matrix::new(1, 1, [1.0e-200]).unwrap()), Ok(()))
  for target in [2.0e-200, 1.0e200] {
    let v = @nmf.Matrix::new(1, 1, [target]).unwrap()
    let expected = target - 1.0e-200
    assert_true(
      (m.reconstruction_error(v).unwrap() / expected - 1.0).abs() < 1.0e-12,
    )
  }
}

///|
test "tiny Frobenius prediction preserves the fixed-H regularized objective" {
  for solver in [@nmf.MU, @nmf.CD] {
    let m = @nmf.NMF::new(
      @nmf.NMFConfig::new(
        n_components=1,
        solver~,
        l1_reg=1.0e-201,
        l2_reg=0.1,
        tol=1.0e-12,
      ),
    )
    assert_eq(m.fit(@nmf.Matrix::new(1, 1, [2.0]).unwrap()), Ok(()))
    let h = m.h().unwrap().get(0, 0).unwrap()
    let x = @nmf.Matrix::new(1, 1, [1.0e-200]).unwrap()
    let w = m.transform(x).unwrap().get(0, 0).unwrap()
    let expected = (h - 0.1) / (h * h + 0.1)
    assert_true((w / 1.0e-200 - expected).abs() < 1.0e-6)
  }
}

///|
test "Frobenius fit confirms a flat sweep before stopping" {
  // The best rank-one approximation discards singular value 1.
  let v = @nmf.Matrix::new(2, 2, [1.0, 0, 0, 2]).unwrap()
  for solver in [@nmf.MU, @nmf.CD] {
    let m = @nmf.NMF::new(
      @nmf.NMFConfig::new(n_components=1, solver~, seed=1744UL),
    )
    m.fit(v).unwrap()
    assert_eq(m.converged(), Ok(true))
    assert_true(m.n_iter().unwrap() < 200)
    assert_true((m.loss_value().unwrap() - 0.5).abs() < 1.0e-6)
  }
}

///|
test "Frobenius transform ignores unsupported columns only during optimization" {
  let v = @nmf.Matrix::new(4, 3, [1.0, 1, 0, 2, 1, 0, 3, 2, 0, 4, 3, 0]).unwrap()
  for solver in [@nmf.MU, @nmf.CD] {
    let m = @nmf.NMF::new(
      @nmf.NMFConfig::new(n_components=2, solver~, seed=42UL),
    )
    m.fit(v).unwrap()
    let h = m.h().unwrap()
    let saved = h.to_array()
    assert_eq(saved[2], 0.0)
    assert_eq(saved[5], 0.0)
    let w = m.w().unwrap().to_array()
    let loss = m.loss_value()
    let steps = m.n_iter()
    let stopped = m.converged()
    let x = @nmf.Matrix::new(1, 3, [3.0, 2, 0]).unwrap()
    let z = @nmf.Matrix::new(1, 3, [3.0, 2, 100]).unwrap()
    let a = m.transform(x).unwrap()
    let b = m.transform(z).unwrap()
    assert_eq(a.to_array(), b.to_array())
    let y = m.inverse_transform(a).unwrap().to_array()
    assert_eq(y, m.inverse_transform(b).unwrap().to_array())
    assert_true((y[0] - 3.0).abs() < 0.0001 && (y[1] - 2.0).abs() < 0.0001)
    let delta = @nmf.frobenius_objective(z, b, h).unwrap() -
      @nmf.frobenius_objective(x, a, h).unwrap()
    assert_true((delta - 5000.0).abs() < 1.0e-10)
    assert_eq(z.to_array()[2], 100.0)
    assert_eq(m.h().unwrap().to_array(), saved)
    assert_eq(m.w().unwrap().to_array(), w)
    assert_eq(m.loss_value(), loss)
    assert_eq(m.n_iter(), steps)
    assert_eq(m.converged(), stopped)
  }
}

///|
test "KL rank one with representable factors beyond the square range" {
  for
    (init, seed, x) in [
      (@nmf.NNDSVD, 42UL, 1.0e155),
      (@nmf.NNDSVDa, 42UL, 1.0e155),
      (@nmf.Random, 42UL, 1.0e308),
      (@nmf.Random, 0UL, 1.0e308),
    ] {
    let m = @nmf.NMF::new(
      @nmf.NMFConfig::new(n_components=1, loss=KLDivergence, init~, seed~),
    )
    let w = m.fit_transform(@nmf.Matrix::new(1, 1, [x]).unwrap()).unwrap()
    let y = m.inverse_transform(w).unwrap().to_array()[0]
    assert_true((y / x - 1.0).abs() < 1.0e-14)
  }
}

///|
test "KL pure L1 transform matches the fixed-H scalar optimum" {
  let m = @nmf.NMF::new(
    @nmf.NMFConfig::new(
      n_components=1,
      loss=KLDivergence,
      init=NNDSVD,
      l1_reg=1.0,
    ),
  )
  m.fit(@nmf.Matrix::new(1, 1, [1.0]).unwrap()).unwrap()
  let h = m.h().unwrap().to_array()[0]
  let w = m
    .transform(@nmf.Matrix::new(1, 1, [1.0e155]).unwrap())
    .unwrap()
    .to_array()[0]
  assert_true((w / (1.0e155 / (h + 1.0)) - 1.0).abs() < 1.0e-14)
}

///|
test "KL linear term offsets an unrepresentable log product" {
  let x = @nmf.Matrix::new(1, 1, [1.0e308]).unwrap()
  let y = @nmf.Matrix::new(1, 1, [1.0e307]).unwrap()
  assert_true(
    (@nmf.kl_divergence(x, y).unwrap() / 1.402585092994046e308 - 1.0).abs() <
    1.0e-14,
  )
}
