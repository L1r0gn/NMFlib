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
    let h = model.h().unwrap()
    for scale in [1.0e-5, 1.0e-8] {
      let x = @nmf.Matrix::new(
        1,
        3,
        Array::makei(3, fn(j) { scale * h.data[j] }),
      ).unwrap()
      let batch = @nmf.Matrix::new(
        3,
        3,
        Array::makei(9, fn(j) {
          if j >= 3 && j < 6 {
            h.data[j - 3] + h.data[j]
          } else {
            x.data[j % 3]
          }
        }),
      ).unwrap()
      let w = model.transform(x).unwrap()
      let y = model.inverse_transform(w).unwrap()
      let mut err = 0.0
      let mut norm = 0.0
      for j in 0..<3 {
        let diff = y.data[j] / scale - h.data[j]
        err += diff * diff
        norm += h.data[j] * h.data[j]
      }
      assert_true((err / norm).sqrt() < 0.08)
      if loss is @nmf.Frobenius {
        // Twice the W-only objective divided by scale². [scale,0] gives 0.1.
        for value in w.data {
          err += 0.1 * (value / scale) * (value / scale)
        }
        assert_true(err <= 0.1)
      }
      let wb = model.transform(batch).unwrap()
      for j in 0..<2 {
        assert_eq(wb.data[j], w.data[j])
        assert_eq(wb.data[4 + j], w.data[j])
      }
    }
    assert_eq(model.h().unwrap().data, h.data)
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
      let y = model.inverse_transform(coeff).unwrap()
      for j in 0..<4 {
        assert_true((y.data[j] / data[j] - 1.0).abs() < 1.0e-12)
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
      let y = model.inverse_transform(w).unwrap()
      for j in 0..<6 {
        assert_true((y.data[j] / v.data[j] - 1.0).abs() < 1.0e-12)
      }
    }
  }
}
