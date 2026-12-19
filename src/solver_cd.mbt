///|
/// Solver output: factors plus honest training metadata.
priv struct CdFit {
  w : Matrix
  h : Matrix
  n_iter : Int32
  loss_value : Double
  converged : Bool
}

///|
/// Sweep a column of H (stride d) or a row of W (stride 1).
/// Solve each coordinate directly from the off-diagonal terms. Subtracting
/// the full gradient step from the old coordinate can erase a tiny solution.
/// grad[p] accumulates contributions from already updated coordinates, then
/// the diagonal and remaining contributions to the final data gradient.
fn cd_sweep(
  gram : Matrix,
  cross : Matrix,
  factor : Matrix,
  start : Int32,
  stride : Int32,
  grad : Array[Double],
  reg : Reg,
) -> Result[Unit, NMFError] {
  let k = gram.rows
  for p in 0..<k {
    grad[p] = 0.0
  }
  for p in 0..<k {
    let idx = start + p * stride
    let diagonal = gram.data[p * k + p]
    let curvature = diagonal + reg.l2
    let mut other = grad[p]
    for q in (p + 1)..<k {
      other += gram.data[p * k + q] * factor.data[start + q * stride]
    }
    let rhs = cross.data[idx] - other - reg.l1
    if curvature.is_nan() ||
      curvature.is_inf() ||
      curvature < 0.0 ||
      rhs.is_nan() ||
      rhs.is_inf() {
      return Err(NumericalError("CD: invalid coordinate subproblem at \{p}"))
    }
    if curvature == 0.0 && rhs > 0.0 {
      return Err(
        NumericalError("CD: zero curvature with negative slope at \{p}"),
      )
    }
    let next = if rhs > 0.0 { rhs / curvature } else { 0.0 }
    if next.is_inf() || next.is_nan() {
      return Err(NumericalError("CD: non-finite step at \{p}"))
    }
    factor.data[idx] = next
    grad[p] -= cross.data[idx]
    for q in 0..<k {
      grad[q] += gram.data[q * k + p] * next
    }
  }
  Ok(())
}

///|
fn cd_update_h(
  gram : Matrix,
  cross : Matrix,
  h : Matrix,
  grad : Array[Double],
  reg : Reg,
) -> Result[Unit, NMFError] {
  for j in 0..<h.cols {
    match cd_sweep(gram, cross, h, j, h.cols, grad, reg) {
      Err(e) => return Err(e)
      Ok(_) => ()
    }
  }
  Ok(())
}

///|
fn cd_update_w(
  gram : Matrix,
  cross : Matrix,
  w : Matrix,
  grad : Array[Double],
  reg : Reg,
) -> Result[Unit, NMFError] {
  for i in 0..<w.rows {
    match cd_sweep(gram, cross, w, i * w.cols, 1, grad, reg) {
      Err(e) => return Err(e)
      Ok(_) => ()
    }
  }
  Ok(())
}

///|
/// CD-Frobenius fit (cyclic coordinate descent for
/// `F = ½‖V − WH‖²_F + l1·(ΣW+ΣH) + (l2/2)(‖W‖²+‖H‖²)`; `no_reg` gives the
/// pre-T12 objective).
///
/// Each outer iteration performs a complete H sweep with W fixed, then a
/// complete W sweep with the updated H fixed, then recomputes the true
/// regularized objective and applies the same relative-change convergence
/// rule as MU. Every coordinate step is the exact minimizer of the
/// regularized one-dimensional subproblem, so the full objective is
/// non-increasing.
/// Gram and cross-product buffers are allocated once and refreshed per
/// iteration (WᵀW, WᵀV, HHᵀ, VHᵀ); the gradient scratch buffer is reused for
/// every column/row. No matrix copies or fresh allocations occur inside the
/// coordinate loops.
///
/// Numerical policy: only exactly-zero curvature is special-cased; positive
/// curvature (including `l2 > 0`) uses the exact line minimizer without an
/// epsilon floor, and a non-finite result is a hard `NumericalError`.
/// Exhausting `max_iter` without meeting `tol` leaves `converged = false`.
fn cd_frobenius_fit(
  v : Matrix,
  k : Int32,
  max_iter : Int32,
  tol : Double,
  seed : UInt64,
  reg : Reg,
) -> Result[CdFit, NMFError] {
  let (w, h) = match random_init(v, k, seed) {
    Ok(pair) => pair
    Err(e) => return Err(e)
  }
  cd_frobenius_fit_from(v, w, h, max_iter, tol, reg)
}

///|
/// CD-Frobenius fit from caller-supplied initial factors. The sweeps, buffers,
/// and convergence behavior are identical to `cd_frobenius_fit`; NNDSVD
/// (T09) supplies its own non-negative W/H.
fn cd_frobenius_fit_from(
  v : Matrix,
  w : Matrix,
  h : Matrix,
  max_iter : Int32,
  tol : Double,
  reg : Reg,
) -> Result[CdFit, NMFError] {
  let n = v.rows
  let d = v.cols
  let k = w.cols
  match require_frobenius_scale(v) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  // Buffers allocated once and reused across iterations.
  let wtw = zeros_buf(k, k) // WᵀW
  let wv = zeros_buf(k, d) // WᵀV
  let hh = zeros_buf(k, k) // HHᵀ
  let vht = zeros_buf(n, k) // VHᵀ
  let grad = Array::make(k, 0.0)
  let wh = zeros_buf(n, d) // WH for the true objective
  matmul_into(w, h, wh)
  let mut prev = match frobenius_reg_from_wh(v, wh, w, h, reg) {
    Ok(f) => f
    Err(e) => return Err(e)
  }
  let noise = frobenius_noise_floor(v)
  let mut loss = prev
  let mut n_iter = 0
  let mut converged = false
  // Confirm a small change on the next sweep. A single flat step
  // can occur while a weak component is starting to grow.
  let mut pending = false
  for iter in 1..<=max_iter {
    n_iter = iter
    // H sweep with W fixed.
    matmul_at_b_into(w, w, wtw)
    matmul_at_b_into(w, v, wv)
    if !all_finite(wtw.data) || !all_finite(wv.data) {
      return Err(
        NumericalError("CD: non-finite Gram or cross product for H update"),
      )
    }
    match cd_update_h(wtw, wv, h, grad, reg) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    // W sweep with the updated H fixed.
    matmul_a_bt_into(h, h, hh)
    matmul_a_bt_into(v, h, vht)
    if !all_finite(hh.data) || !all_finite(vht.data) {
      return Err(
        NumericalError("CD: non-finite Gram or cross product for W update"),
      )
    }
    match cd_update_w(hh, vht, w, grad, reg) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    // True regularized objective from the freshly updated factors.
    matmul_into(w, h, wh)
    let f = match frobenius_reg_from_wh(v, wh, w, h, reg) {
      Ok(x) => x
      Err(e) => return Err(e)
    }
    loss = f
    let small = converged_within(f, prev, noise, tol)
    if small && (pending || tol == 0.0 || f == 0.0) {
      converged = true
      break
    }
    pending = small
    prev = f
  }
  Ok({ w, h, n_iter, loss_value: loss, converged, })
}

///|
/// CD-Frobenius with H fixed: solves `X ≈ W·H` for W only (used by
/// `NMF::transform`). `HHᵀ` and `XHᵀ` are constant across iterations and are
/// precomputed once; each iteration performs a full cyclic W sweep with the
/// regularized coordinate update (`curvature = HHᵀ[p,p] + l2`,
/// `gradient = HHᵀ·w_i − XHᵀ[i,:] + l1 + l2·w_p`) followed by the same
/// relative-objective convergence test on the W-dependent objective.
fn cd_frobenius_transform(
  x : Matrix,
  h : Matrix,
  max_iter : Int32,
  tol : Double,
  seed : UInt64,
  reg : Reg,
  gram? : Matrix,
) -> Result[Matrix, NMFError] {
  let m = x.rows
  let k = h.rows
  let d = h.cols
  match require_frobenius_scale(x) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let w = match random_init_w(x, k, seed) {
    Ok(w) => w
    Err(e) => return Err(e)
  }
  let hh = match gram {
    Some(g) => g
    None => transform_gram(h)
  }
  let vht = zeros_buf(m, k)
  matmul_a_bt_into(x, h, vht) // XHᵀ, constant
  if !all_finite(hh.data) || !all_finite(vht.data) {
    return Err(NumericalError("CD transform: non-finite Gram or cross product"))
  }
  let grad = Array::make(k, 0.0)
  let wh = zeros_buf(m, d)
  matmul_into(w, h, wh)
  let mut prev = match frobenius_reg_from_wh(x, wh, w, h, reg, fixed_h=true) {
    Ok(f) => f
    Err(e) => return Err(e)
  }
  let noise = frobenius_noise_floor(x)
  for _ in 1..<=max_iter {
    match cd_update_w(hh, vht, w, grad, reg) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    matmul_into(w, h, wh)
    let f = match frobenius_reg_from_wh(x, wh, w, h, reg, fixed_h=true) {
      Ok(x) => x
      Err(e) => return Err(e)
    }
    if converged_within(f, prev, noise, tol) {
      break
    }
    prev = f
  }
  Ok(w)
}
