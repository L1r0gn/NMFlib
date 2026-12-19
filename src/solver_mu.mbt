///|
/// Solver output: factors plus honest training metadata.
priv struct MuFit {
  w : Matrix
  h : Matrix
  n_iter : Int32
  loss_value : Double
  converged : Bool
}

///|
/// Rounding-noise level of the Frobenius objective, as a fraction of
/// `½‖V‖²_F` (the objective of the trivial all-zero factorization). Used as the
/// absolute escape hatch of the convergence test, which keeps that test
/// invariant under a rescaling of V.
let frobenius_noise_rel : Double = 1.0e-16

///|
/// Rounding-noise level of the KL objective, as a fraction of `ΣV`. The KL
/// terms `V·log(V/WH) − V + WH` cancel to second order, so the computed
/// objective carries an absolute error of about `1e-16·ΣV` even though the true
/// divergence keeps shrinking.
let kl_noise_rel : Double = 1.0e-16

///|
/// Noise floor of the Frobenius objective for the given data: `½‖V‖²_F`
/// scaled by `frobenius_noise_rel`. A non-finite sum (data beyond the
/// representable range) yields 0, which degrades the test to a purely
/// relative one instead of inventing a threshold.
fn frobenius_noise_floor(v : Matrix) -> Double {
  let mut s = 0.0
  for x in v.data {
    s = s + x * x
  }
  if s.is_nan() || s.is_inf() {
    return 0.0
  }
  frobenius_noise_rel * 0.5 * s
}

///|
/// Noise floor of the KL objective for the given data: `ΣV` scaled by
/// `kl_noise_rel`.
fn kl_noise_floor(v : Matrix) -> Double {
  let mut s = 0.0
  for x in v.data {
    s = s + x
  }
  if s.is_nan() || s.is_inf() {
    return 0.0
  }
  kl_noise_rel * s
}

///|
/// Smallest positive normal double. Below it a value keeps only a handful of
/// significant bits (the subnormal grid is `4.9e-324` wide), so differences of
/// such values are quantized and an "unchanged objective" no longer proves
/// stagnation.
let min_normal : Double = 2.2250738585072014e-308

///|
/// Rejects data whose squared magnitude is not representable with full
/// precision. The Frobenius solvers form `WᵀW·H` and `½‖V−WH‖²_F`, both
/// quadratic or higher in the data scale, so `‖V‖²_F` is the first quantity to
/// lose precision. Once it drops below the normal range two things go wrong:
/// every denominator collapses towards zero and the factors decay to zero, and
/// the objective itself is quantized so coarsely that the convergence test can
/// no longer tell progress from stagnation — a near-zero reconstruction that
/// would then be reported as converged. Reporting the range violation is the
/// only honest option. An all-zero matrix is legal and passes: it has no scale
/// to represent.
fn require_frobenius_scale(v : Matrix) -> Result[Unit, NMFError] {
  let mut s = 0.0
  for x in v.data {
    s = s + x * x
  }
  if s.is_nan() || s.is_inf() {
    return Err(NumericalError("Frobenius solver: ‖V‖²_F overflowed"))
  }
  if s < min_normal {
    for x in v.data {
      if x != 0.0 {
        return Err(
          NumericalError(
            "Frobenius solver: ‖V‖²_F is subnormal or underflowed; the data magnitude is below the representable range",
          ),
        )
      }
    }
  }
  Ok(())
}

///|
/// Scale-free convergence test: the objective has converged when its change
/// is small *relative to itself* (`|F − F_prev| <= tol·|F_prev|`) or when it
/// has reached the rounding-noise level `noise` of the data at hand, where no
/// further progress is representable.
///
/// Both clauses are needed. An absolute denominator floor (the previous
/// `max(1, |F_prev|)`) made every objective below 1 — any low-magnitude V,
/// where `F = ½‖V−WH‖²_F` is far below 1 — look converged after a single
/// iteration no matter how poor the fit was. A purely relative test, on the
/// other hand, never settles on an exactly decomposable matrix, because the
/// objective decays geometrically into the rounding-noise floor and then
/// jitters there.
///
/// `F <= noise` is honest by construction: `noise = 1e-16·½‖V‖²_F` bounds the
/// relative reconstruction error by `1e-8`. The other two clauses compare
/// differences of successive objectives, so they are only trusted while the
/// objective is a normal double; below that range a quantized `ΔF = 0` would
/// claim convergence for a fit that is still improving, and the run simply
/// continues instead.
///
/// `tol = 0` keeps its documented meaning: only an unchanged objective counts
/// as converged.
fn converged_within(
  f : Double,
  prev : Double,
  noise : Double,
  tol : Double,
) -> Bool {
  let delta = (f - prev).abs()
  if tol <= 0.0 {
    // Documented meaning: only an unchanged objective counts. Below the
    // normal range an unchanged objective proves nothing (quantization), so
    // only the trivially zero objective qualifies.
    return delta == 0.0 && (prev == 0.0 || prev.abs() >= min_normal)
  }
  if f <= noise {
    return true
  }
  if prev.abs() < min_normal {
    return false
  }
  delta <= tol * prev.abs() || delta <= noise
}

///|
/// Nonnegative a*b/den with a strictly positive denominator.
/// Keep the usual order for normal products. On underflow divide the
/// smaller factor first, on overflow divide the larger one first. This
/// avoids losing a representable update to an intermediate product.
fn mu_mul_div(a : Double, b : Double, den : Double) -> Double {
  let product = a * b
  if product < min_normal && den < 1.0 {
    if a < b {
      a / den * b
    } else {
      b / den * a
    }
  } else if product.is_inf() && den > 1.0 {
    if a > b {
      a / den * b
    } else {
      b / den * a
    }
  } else {
    product / den
  }
}

///|
/// MU-Frobenius fit (Lee & Seung 2001), minimizing
/// `F = ½‖V − WH‖²_F + Ω(W,H)` (Ω is zero for `no_reg`).
///
/// Per outer iteration, H is updated first, then W:
/// ```text
/// H ← H ⊙ (WᵀV) ⊘ ((WᵀW)H + l1 + l2·H)
/// W ← W ⊙ (VHᵀ) ⊘ (W(HHᵀ) + l1 + l2·W)
/// ```
/// The `l1` term is the derivative of `l1·ΣH`, the `l2·H` term the derivative
/// of `(l2/2)‖H‖²_F`; both enter the denominator exactly as the auxiliary
/// (majorize–minimize) function prescribes, so each step never increases the
/// regularized objective. With `no_reg` the denominators are bit-for-bit the
/// pre-T12 values.
/// Every strictly positive denominator is used exactly — no epsilon floor, so
/// the update stays scale-invariant for low-magnitude V. A zero denominator
/// means the matching W column is zero *and* there is no regularization
/// gradient; the numerator `WᵀV` is then zero as well (or the entry itself is
/// zero), so the coordinate cannot influence WH and is canonicalized to zero
/// instead of dividing by zero.
/// Gram matrices WᵀW and HHᵀ are reused so each iteration costs
/// O(ndk + nk² + dk²) instead of recomputing full triple products.
/// The true regularized objective is recomputed from a fresh WH every
/// iteration and drives the convergence test; exhausting max_iter without
/// meeting tol leaves `converged = false`.
fn mu_frobenius_fit(
  v : Matrix,
  k : Int32,
  max_iter : Int32,
  tol : Double,
  seed : UInt64,
  reg : Reg,
) -> Result[MuFit, NMFError] {
  let (w, h) = match random_init(v, k, seed) {
    Ok(pair) => pair
    Err(e) => return Err(e)
  }
  mu_frobenius_fit_from(v, w, h, max_iter, tol, reg)
}

///|
/// MU-Frobenius fit from caller-supplied initial factors. The update rules,
/// buffers, and convergence behavior are identical to `mu_frobenius_fit`;
/// this entry point lets NNDSVD (T09) supply its own non-negative W/H while
/// keeping Random initialization bit-for-bit unchanged.
fn mu_frobenius_fit_from(
  v : Matrix,
  w : Matrix,
  h : Matrix,
  max_iter : Int32,
  tol : Double,
  reg : Reg,
) -> Result[MuFit, NMFError] {
  let n = v.rows
  let d = v.cols
  let k = w.cols
  match require_frobenius_scale(v) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  // Scratch buffers allocated once and reused every iteration.
  let wv = zeros_buf(k, d) // WᵀV
  let ww = zeros_buf(k, k) // WᵀW
  let wwh = zeros_buf(k, d) // (WᵀW)H
  let vht = zeros_buf(n, k) // VHᵀ
  let hh = zeros_buf(k, k) // HHᵀ
  let whht = zeros_buf(n, k) // W(HHᵀ)
  let wh = zeros_buf(n, d) // WH for the objective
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
    // H update.
    matmul_at_b_into(w, v, wv)
    matmul_at_b_into(w, w, ww)
    matmul_into(ww, h, wwh)
    for idx in 0..<h.data.length() {
      let den = wwh.data[idx] + reg.l1 + reg.l2 * h.data[idx]
      if den > 0.0 {
        h.data[idx] = mu_mul_div(h.data[idx], wv.data[idx], den)
      } else {
        h.data[idx] = 0.0
      }
    }
    if !all_finite(h.data) {
      return Err(NumericalError("H became non-finite during MU updates"))
    }
    // W update.
    matmul_a_bt_into(v, h, vht)
    matmul_a_bt_into(h, h, hh)
    matmul_into(w, hh, whht)
    for idx in 0..<w.data.length() {
      let den = whht.data[idx] + reg.l1 + reg.l2 * w.data[idx]
      if den > 0.0 {
        w.data[idx] = mu_mul_div(w.data[idx], vht.data[idx], den)
      } else {
        w.data[idx] = 0.0
      }
    }
    if !all_finite(w.data) {
      return Err(NumericalError("W became non-finite during MU updates"))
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
/// MU-Frobenius with H fixed: solves `X ≈ W·H` for W only (used by
/// `NMF::transform`). XHᵀ and HHᵀ are constant across iterations and
/// precomputed once.
///
/// Exclude the fixed H penalty when measuring relative progress in W.
fn mu_frobenius_transform(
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
  let vht = zeros_buf(m, k)
  matmul_a_bt_into(x, h, vht) // XHᵀ, constant
  let hh = match gram {
    Some(g) => g
    None => transform_gram(h)
  }
  let whht = zeros_buf(m, k)
  let wh = zeros_buf(m, d)
  matmul_into(w, h, wh)
  let mut prev = match frobenius_reg_from_wh(x, wh, w, h, reg, fixed_h=true) {
    Ok(f) => f
    Err(e) => return Err(e)
  }
  let noise = frobenius_noise_floor(x)
  for _ in 1..<=max_iter {
    matmul_into(w, hh, whht)
    for idx in 0..<w.data.length() {
      let den = whht.data[idx] + reg.l1 + reg.l2 * w.data[idx]
      if den > 0.0 {
        w.data[idx] = mu_mul_div(w.data[idx], vht.data[idx], den)
      } else {
        w.data[idx] = 0.0
      }
    }
    if !all_finite(w.data) {
      return Err(NumericalError("W became non-finite during transform updates"))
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

///|
/// Computes the KL update ratio `R = V ⊘ WH` into `ratio`.
///
/// Zero policy: `V=0` gives ratio 0 for both `WH=0` and `WH>0`; `V>0, WH=0`
/// is an infinite KL objective and returns `NumericalError` instead of silently
/// substituting 0. Any non-finite ratio or negative entry is rejected.
fn kl_ratio_into(
  v : Matrix,
  wh : Matrix,
  ratio : Matrix,
) -> Result[Unit, NMFError] {
  let d = v.cols
  for idx in 0..<v.data.length() {
    let x = v.data[idx]
    let y = wh.data[idx]
    let i = idx / d
    let j = idx % d
    if x.is_nan() || x.is_inf() || y.is_nan() || y.is_inf() {
      return Err(NumericalError("KL update: non-finite V/WH at (\{i},\{j})"))
    }
    if x < 0.0 || y < 0.0 {
      return Err(NegativeEntry(i, j))
    }
    if x == 0.0 {
      // V=0: the ratio is 0 by the 0/0 and 0/WH limits; no division occurs.
      ratio.data[idx] = 0.0
    } else if y == 0.0 {
      return Err(
        NumericalError("KL update: infinite ratio, V>0 and WH=0 at (\{i},\{j})"),
      )
    } else {
      let r = x / y
      if r.is_nan() || r.is_inf() {
        return Err(NumericalError("KL update: non-finite ratio at (\{i},\{j})"))
      }
      ratio.data[idx] = r
    }
  }
  Ok(())
}

///|
/// Jensen's bound for -V log(WH) uses the old component shares.
/// Per coordinate, minimize b*x - a*log(x) + l2*x²/2, where
/// a = old*num and b = sum of the fixed factor + l1.
/// Solve l2*x² + b*x = a, scaling by the dominant term to avoid
/// cancellation and squaring large coefficients.
fn kl_coordinate(old : Double, num : Double, b : Double, l2 : Double) -> Double {
  if l2 == 0.0 {
    return mu_mul_div(old, num, b)
  }
  if old == 0.0 || num == 0.0 {
    return 0.0
  }
  let root_a = old.sqrt() * num.sqrt()
  let root_l2 = l2.sqrt()
  let ratio = b / root_a / root_l2
  if ratio > 1.0 {
    let t = 1.0 / ratio
    mu_mul_div(old, num, b) / (0.5 + (0.25 + t * t).sqrt())
  } else {
    let t = 0.5 * ratio
    root_a / root_l2 / (t + (1.0 + t * t).sqrt())
  }
}

///|
/// H update with num = WᵀR. A zero column sum and zero L1
/// leave only the quadratic penalty, minimized at zero.
fn kl_update_h_from_ratio(
  w : Matrix,
  ratio : Matrix,
  h : Matrix,
  numerator : Matrix,
  colsum : Array[Double],
  reg : Reg,
) -> Result[Unit, NMFError] {
  let k = w.cols
  let d = h.cols
  matmul_at_b_into(w, ratio, numerator)
  if !all_finite(numerator.data) {
    return Err(NumericalError("KL H update: WᵀR is non-finite"))
  }
  for p in 0..<k {
    let mut s = 0.0
    for i in 0..<w.rows {
      s = s + w.data[i * k + p]
    }
    if s.is_nan() || s.is_inf() || s < 0.0 {
      return Err(NumericalError("KL H update: invalid colsum(W)"))
    }
    colsum[p] = s
  }
  for p in 0..<k {
    for j in 0..<d {
      let idx = p * d + j
      let old = h.data[idx]
      let den = colsum[p] + reg.l1
      if den == 0.0 {
        h.data[idx] = 0.0
      } else {
        let num = numerator.data[idx]
        if num.is_nan() || num.is_inf() || num < 0.0 {
          return Err(
            NumericalError("KL H update: invalid numerator at component \{p}"),
          )
        }
        let next = kl_coordinate(old, num, den, reg.l2)
        if next.is_nan() || next.is_inf() {
          return Err(
            NumericalError("KL H update: non-finite update at component \{p}"),
          )
        }
        h.data[idx] = next
      }
    }
  }
  if !all_finite(h.data) {
    return Err(NumericalError("H became non-finite during KL updates"))
  }
  for x in h.data {
    if x < 0.0 {
      return Err(NumericalError("H became negative during KL updates"))
    }
  }
  Ok(())
}

///|
/// Symmetric W update with num = R Hᵀ, also used for fixed H.
fn kl_update_w_from_ratio(
  h : Matrix,
  ratio : Matrix,
  w : Matrix,
  numerator : Matrix,
  rowsum : Array[Double],
  reg : Reg,
) -> Result[Unit, NMFError] {
  let k = h.rows
  matmul_a_bt_into(ratio, h, numerator)
  if !all_finite(numerator.data) {
    return Err(NumericalError("KL W update: RHᵀ is non-finite"))
  }
  for p in 0..<k {
    let mut s = 0.0
    for j in 0..<h.cols {
      s = s + h.data[p * h.cols + j]
    }
    if s.is_nan() || s.is_inf() || s < 0.0 {
      return Err(NumericalError("KL W update: invalid rowsum(H)"))
    }
    rowsum[p] = s
  }
  for p in 0..<k {
    for i in 0..<w.rows {
      let idx = i * k + p
      let old = w.data[idx]
      let den = rowsum[p] + reg.l1
      if den == 0.0 {
        w.data[idx] = 0.0
      } else {
        let num = numerator.data[idx]
        if num.is_nan() || num.is_inf() || num < 0.0 {
          return Err(
            NumericalError("KL W update: invalid numerator at component \{p}"),
          )
        }
        let next = kl_coordinate(old, num, den, reg.l2)
        if next.is_nan() || next.is_inf() {
          return Err(
            NumericalError("KL W update: non-finite update at component \{p}"),
          )
        }
        w.data[idx] = next
      }
    }
  }
  if !all_finite(w.data) {
    return Err(NumericalError("W became non-finite during KL updates"))
  }
  for x in w.data {
    if x < 0.0 {
      return Err(NumericalError("W became negative during KL updates"))
    }
  }
  Ok(())
}

///|
/// MU-KL fit. Each iteration recomputes WH and R before H, recomputes them
/// after H, then updates W; the true regularized generalized KL divergence
/// drives the convergence test. This is a separate branch from Frobenius MU:
/// the Frobenius update rules and their zero-denominator semantics are
/// unchanged, and the shared scale-free convergence test applies here too.
fn mu_kl_fit(
  v : Matrix,
  k : Int32,
  max_iter : Int32,
  tol : Double,
  seed : UInt64,
  reg : Reg,
) -> Result[MuFit, NMFError] {
  let (w, h) = match random_init(v, k, seed) {
    Ok(pair) => pair
    Err(e) => return Err(e)
  }
  mu_kl_fit_from(v, w, h, max_iter, tol, reg)
}

///|
/// MU-KL fit from caller-supplied initial factors. NNDSVD/NNDSVDa factors are
/// used as-is; this routine does not alter the public initialization output
/// and does not substitute a different Init. It does not add a positive floor:
/// if `V>0` and `WH=0`, it returns `NumericalError` rather than silently
/// changing the objective.
fn mu_kl_fit_from(
  v : Matrix,
  w : Matrix,
  h : Matrix,
  max_iter : Int32,
  tol : Double,
  reg : Reg,
) -> Result[MuFit, NMFError] {
  let n = v.rows
  let d = v.cols
  let k = w.cols
  let wh = zeros_buf(n, d)
  let ratio = zeros_buf(n, d)
  let wtr = zeros_buf(k, d)
  let rht = zeros_buf(n, k)
  let colsum = Array::make(k, 0.0)
  let rowsum = Array::make(k, 0.0)
  matmul_into(w, h, wh)
  let mut prev = match kl_reg_from_wh(v, wh, w, h, reg) {
    Ok(x) => x
    Err(e) => return Err(e)
  }
  let noise = kl_noise_floor(v)
  let mut loss = prev
  let mut n_iter = 0
  let mut converged = false
  for iter in 1..<=max_iter {
    n_iter = iter
    match kl_ratio_into(v, wh, ratio) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    match kl_update_h_from_ratio(w, ratio, h, wtr, colsum, reg) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    // W uses the ratio from the updated H, never the stale H ratio.
    matmul_into(w, h, wh)
    match kl_ratio_into(v, wh, ratio) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    match kl_update_w_from_ratio(h, ratio, w, rht, rowsum, reg) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    matmul_into(w, h, wh)
    let f = match kl_reg_from_wh(v, wh, w, h, reg) {
      Ok(x) => x
      Err(e) => return Err(e)
    }
    loss = f
    if converged_within(f, prev, noise, tol) {
      converged = true
      break
    }
    prev = f
  }
  Ok({ w, h, n_iter, loss_value: loss, converged, })
}

///|
/// MU-KL transform: H is fixed from training and W is optimized for new data
/// `X ≈ WH` with the same W update as fit, using the true
/// regularized KL objective for convergence. No H retraining, no solver
/// switch, and no model mutation. The fixed H penalty is excluded.
fn mu_kl_transform(
  x : Matrix,
  h : Matrix,
  max_iter : Int32,
  tol : Double,
  seed : UInt64,
  reg : Reg,
) -> Result[Matrix, NMFError] {
  let m = x.rows
  let k = h.rows
  let d = h.cols
  let w = match random_init_w(x, k, seed) {
    Ok(w) => w
    Err(e) => return Err(e)
  }
  let wh = zeros_buf(m, d)
  let ratio = zeros_buf(m, d)
  let rht = zeros_buf(m, k)
  let rowsum = Array::make(k, 0.0)
  matmul_into(w, h, wh)
  let mut prev = match kl_reg_from_wh(x, wh, w, h, reg, fixed_h=true) {
    Ok(x) => x
    Err(e) => return Err(e)
  }
  let noise = kl_noise_floor(x)
  for _ in 1..<=max_iter {
    match kl_ratio_into(x, wh, ratio) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    match kl_update_w_from_ratio(h, ratio, w, rht, rowsum, reg) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    matmul_into(w, h, wh)
    let f = match kl_reg_from_wh(x, wh, w, h, reg, fixed_h=true) {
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
