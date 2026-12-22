"""Tests of Algorithm 3.1 with the parameter selection of Section 5 on the 1D deblurring problem of the paper (Section 7.1):
n = 128 points in [-1, 1], normalized Gaussian blur of width 0.04, noise sigma = 0.03, data from a 32 times finer grid.
All parts use 10 noise realizations (seeds 1000, ..., 1009).
Proposed method (pwsmooth.map_eb): inverse gamma hyperprior with beta = 1/2, vt from the rule with NJ = 3 and delta = 0.5, IAS with
the initial kernel parameters (alpha0 = variance of the data, ell0 = 0.5), then IAS with empirical Bayes updates of (alpha, ell).
No method uses the true signal for its parameters. The true signal enters the error measures and, in part oracle, the best vt in
hindsight for the proposed method, which serves to assess the rule.
PART:
  main       proposed method, empirical Bayes from the first iteration on (each of the three starts), kernel fixed at its initial values, and the two limiting
             cases (GP only, jumps only)
  alt        other hyperpriors (IG(1, 1e-4); beta = 1 with vt from the analogous rule), two stages as above
  init I     other initial kernel parameters (I = 0, 1: two halves of the list); errors after the first stage (kernel fixed at the
             initial values) and after both stages
  oracle I   proposed method for 14 values of vt, among them the value of the rule; realizations 2 I and 2 I + 1 (I = 0, ..., 4)
  oracle     (without I) collects the five files: error with the rule against the errors with the best vt in hindsight
  rule NJ    the rule with the given NJ and delta = 0.25, 0.5, 1 (one call per NJ)
  noise      sigma = 0.006, 0.03, 0.06
  grid N     N grid points
  signals    signals without jumps / without smooth part
  compare M  M observations (128, 64, or 32; every (128/M)-th grid point); the proposed method, the two limiting cases, and other methods: total variation (TV) and second-order total generalized
             variation (TGV, weights 1 : 2) with the discrepancy principle |F x - y|^2 = m sigma^2; the hierarchical prior for the
             second and third differences without smooth part (IAS, beta = 1/2, vt from the rule with 2 NJ and 3 NJ large differences); the convex
             limit (3.11) of the proposed model (smooth part plus l1 norm of the increments, kernel parameters of the proposed method)
             with the weight from the analogue of the rule for the Laplace prior, lam = log((n - 1)/NJ)/delta, and with the
             discrepancy principle; the residual prior transform of Xiao & Gelb (2026) with the parameters of their paper (see xiao_gelb).
  pragliola M  the overcomplete model of Pragliola, Calvetti, Somersalo (2022) (overcomplete.py) for M observations, with the
             expected number of nonzero coefficients kbar = NJ = 3 (the information of our rule) and kbar = 10, 30, 100.
             The l1 problems are solved by a log-barrier interior-point method (l1solve).
  tex        rows of the table of the paper from the three files of compare
  solver     check of the interior-point method against L-BFGS-B for one TV problem
  fig        figures for the first realization (needs oracle): for 32 observations, the data and the MAP estimate with its two
             parts (OUTPREFIX_recon) and the estimates of all methods of the table (OUTPREFIX_methods), both figures of the paper;
             the error as a function of vt for 128 observations (OUTPREFIX_rule); pdf and png
  teaser     figure of the introduction for the first realization and 32 observations: truth (dashed) with the estimates of GP only, the hierarchical
             prior for the first differences, and the proposed method (OUTPREFIX_teaser; pdf and png)
Every part writes OUTPREFIX_PART[_ARG].json.
Errors are relative l1 errors in percent. A jump is a cluster of neighboring increments with |w_k| > 0.1 whose sum exceeds 0.25 in
absolute value; it counts as found if it lies within 2/127 (one cell of the grid with n = 128) of a true jump and has the right sign.
usage: python run_deblurring.py OUTPREFIX PART [ARG]"""
import sys, json, time, numpy as np, scipy.linalg as sl, scipy.sparse as sp, scipy.optimize as so
import pwsmooth as pw
pre, part = sys.argv[1], sys.argv[2]; arg = sys.argv[3] if len(sys.argv) > 3 else None
SM = lambda t: 0.6*np.sin(1.5*np.pi*t) + 0.4*t**2; JP = lambda t: 1.0*(t > -0.45) - 1.6*(t > 0.25) + 0.7*(t > 0.6); JUMPS = [(-0.45, 1.0), (0.25, -1.6), (0.6, 0.7)]
SIGNALS = {"piecewise smooth": (lambda t: SM(t) + JP(t), True), "smooth": (SM, False), "piecewise constant": (lambda t: 0.5 + JP(t), True)}
rel = lambda x, x0: float(100*np.abs(x - x0).sum()/np.abs(x0).sum())

def setup(n=128, signal="piecewise smooth", sig=0.03, seed=0, width=0.04, refine=32, m=None):
    """m: number of observations (default n); for m < n the blurred signal is observed at every (n/m)-th grid point."""
    fun = SIGNALS[signal][0]; t = np.linspace(-1, 1, n); A = np.exp(-0.5*((t[:, None] - t[None])/width)**2); F = A/A.sum(1, keepdims=True)
    tf = np.linspace(-1, 1, (n - 1)*refine + 1); wq = np.full(len(tf), tf[1] - tf[0]); wq[[0, -1]] *= 0.5
    Kf = np.exp(-0.5*((t[:, None] - tf[None])/width)**2)*wq; clean = (Kf @ fun(tf))/Kf.sum(1)
    y = clean + sig*np.random.default_rng(1000 + seed).standard_normal(n); idx = np.arange(n) if m is None else np.arange(n//(2*m), n, n//m)
    return t, F[idx], y[idx], fun(t)

def jumps(t, w, has_jumps=True, thr=0.1, min_size=0.25):
    idx = np.flatnonzero(np.abs(w) > thr); cl = [c for c in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(c) and abs(w[c].sum()) > min_size]
    used = set(); dh = []; tol = 2/127                                # tolerance for the location: one cell of the grid with n = 128
    for a, s in (JUMPS if has_jumps else []):
        for j, c in enumerate(cl):
            if j not in used and t[c[0]] - tol < a <= t[c[-1] + 1] + tol and np.sign(w[c].sum()) == np.sign(s): used.add(j); dh.append(abs(w[c].sum() - s)); break
    return len(used), len(cl) - len(used), dh

def cells(t, x, truth):
    """for every true jump: offset (in cells) of the largest increment of x with the right sign within three cells, and the share of the
    true height in this increment; also the relative l1 error (%) without the 12 grid points next to the jumps (two on either side)."""
    dx = np.diff(x); off = []; share = []; near = np.zeros(len(t), bool)
    for a, h in JUMPS:
        k = int(np.searchsorted(t, a)) - 1; win = np.arange(k - 3, k + 4); j = win[np.argmax(np.sign(h)*dx[win])]; off.append(int(j - k)); share.append(float(dx[j]/h)); near[k - 1:k + 3] = True
    return off, share, float(100*np.abs(x - truth)[~near].sum()/np.abs(truth[~near]).sum())

def stats(v): return dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v)))
def collect(rows, has_jumps=True):
    out = dict(err=stats([r["err"] for r in rows]))
    for k in ("found", "spurious", "it", "alpha", "ell", "err_smooth", "err_jump", "err1", "time"):
        if k in rows[0]: out[k] = stats([r[k] for r in rows])
    if "found" in rows[0]: out["all_found_no_spurious"] = int(sum(r["found"] == (3 if has_jumps else 0) and r["spurious"] == 0 for r in rows)); out["runs"] = len(rows)
    if "height_err" in rows[0]: out["height_err_max"] = float(max([max(r["height_err"]) if r["height_err"] else 0.0 for r in rows]))
    return out
def one(t, F, y, truth, sig, beta, vt, has_jumps=True, mode="eb2", **kw):
    """mode: eb2 = proposed two stages, eb0_ones/eb0_mode/eb0_hybrid = empirical Bayes from the first iteration on, from one start (theta = 1,
    hyperprior mode, global hybrid) and the initial kernel parameters of pwsmooth.map_eb (objectives are not comparable across kernels, so no
    selection among starts), fixed = kernel parameters fixed (alpha, ell in kw).
    vt is relative to the variance of the data (delta in the rule is in units of sd(y)); the level s0 defaults to sd(y) in pwsmooth."""
    vt = vt*float(np.var(y))
    t0 = time.time(); r = pw.map_eb(F, y, sig, t, beta, vt, **kw) if mode == "eb2" else (pw.ias(F, y, sig, t, beta, vt, float(np.var(y)), float(t[-1] - t[0])/4, eb=True, theta0=(vt/(beta + 1) if mode == "eb0_mode" else None), hybrid=(mode == "eb0_hybrid"), **kw) if mode.startswith("eb0") else pw.ias_best(F, y, sig, t, beta, vt, **kw)); f, s, dh = jumps(t, r["w"], has_jumps)
    d = dict(err=rel(r["x"], truth), found=f, spurious=s, height_err=dh, it=r["it"] + r.get("it1", 0), alpha=r["alpha"], ell=r["ell"], time=time.time() - t0, conv=r["converged"])
    if has_jumps and kw.get("alpha", 1) != 0: d["err_smooth"] = rel(r["xs"], SM(t)); d["err_jump"] = rel(pw.sum_matrix(len(t)) @ r["w"], JP(t))
    if mode == "eb2": d["err1"] = rel(r["x1"], truth)
    return d, r
def show(name, c): print(f"   {name:44s} err {c['err']['mean']:5.2f} % [{c['err']['min']:.2f}, {c['err']['max']:.2f}]" + (f"  found {c['found']['mean']:.2f}/3, spurious {c['spurious']['mean']:.2f}, clean runs {c['all_found_no_spurious']}/{c['runs']}" if "found" in c else "") + (f"  it {c['it']['mean']:.1f}" if "it" in c else "") + (f"  alpha {c['alpha']['mean']:.2f} ell {c['ell']['mean']:.2f}" if "alpha" in c else "") + (f"  first stage {c['err1']['mean']:.2f} %" if "err1" in c else ""), flush=True)

def l1solve(A, y, sig, L, lam, gap=1e-8, mu=30.0):
    """min_z |A z - y|^2/(2 sig^2) + sum_i lam_i |(L z)_i| by a log-barrier interior-point method: Newton's method for
    t (|A z - y|^2/(2 sig^2) + lam^T u) - sum_i log(u_i^2 - (L z)_i^2), where t grows by the factor mu until the bound 2 m/t for the
    duality gap is below gap times the objective. Returns z and two diagnostics for z and the dual point q of the last iterate:
    the relative gap (lam^T |L z| - q^T L z)/objective and the relative residual of A^T (A z - y)/sig^2 + L^T q = 0."""
    m, N = L.shape; H = A.T @ A/sig**2; g0 = A.T @ y/sig**2; Ls = sp.csr_matrix(L); Lt = Ls.T.tocsr()
    ri = np.repeat(np.arange(m), np.diff(Ls.indptr)); ci, vi = Ls.indices, Ls.data; cnt = np.diff(Ls.indptr)[ri]      # pairs of nonzeros in the same row of L
    ia = np.repeat(np.arange(len(ri)), cnt); ib = Ls.indptr[ri[ia]] + np.arange(len(ia)) - np.repeat(np.cumsum(cnt) - cnt, cnt); rows, flat, coef = ri[ia], ci[ia]*N + ci[ib], vi[ia]*vi[ib]
    z = np.linalg.solve(H + L.T @ (lam[:, None]*L), g0); w = Ls @ z; u = np.abs(w) + 0.5*np.abs(w).max()
    f = lambda z, u: 0.5*np.sum((A @ z - y)**2)/sig**2 + lam @ u; phi = lambda z, u, w, t: t*f(z, u) - np.log(u + w).sum() - np.log(u - w).sum(); t = 2*m/f(z, u)
    while True:
        last = 2*m/t < gap*f(z, np.abs(w))
        for _ in range(100):
            a = 1/(u + w); b = 1/(u - w); gz = t*(H @ z - g0) + Lt @ (b - a); gu = t*lam - a - b; d1 = a*a + b*b; d2 = a*a - b*b
            M = t*H + np.bincount(flat, weights=(4*a*a*b*b/d1)[rows]*coef, minlength=N*N).reshape(N, N); rhs = -gz + Lt @ (d2/d1*gu)      # t H + L^T diag(.) L
            try: dz = sl.cho_solve(sl.cho_factor(M, check_finite=False), rhs, check_finite=False)
            except sl.LinAlgError: dz = np.linalg.solve(M, rhs)
            dw = Ls @ dz; du = -(gu + d2*dw)/d1; dec = -(gz @ dz + gu @ du)
            if not dec > 1e-3: break
            st = 1.0; p0 = phi(z, u, w, t)
            while st > 1e-14:
                zn, un, wn = z + st*dz, u + st*du, w + st*dw
                if np.all(un - np.abs(wn) > 0) and phi(zn, un, wn, t) <= p0 - 0.01*st*dec: break
                st *= 0.5
            if st <= 1e-14: break
            z, u, w = zn, un, wn
        if last: break
        t *= mu
    q = np.clip((1/(u - w) - 1/(u + w))/t, -lam, lam)
    return z, np.array([(lam @ np.abs(w) - q @ w)/f(z, np.abs(w)), np.abs(H @ z - g0 + Lt @ q).max()/np.abs(g0).max()])

def ias_diff(F, y, sig, L, beta, vt, tol=1e-8, it_max=500):
    """IAS for the hierarchical prior without smooth part: L x | theta ~ N(0, D_theta), theta_k ~ IG(beta, vt), flat on the null space of L."""
    FtF = F.T @ F/sig**2; Fty = F.T @ y/sig**2; best = None
    for start in ("ones", "mode", "hybrid"):                                         # three starts (Remark 3.2): keep the smallest objective
        th = np.ones(L.shape[0]) if start == "ones" else np.full(L.shape[0], vt/(beta + 1))
        if start == "hybrid":                                                         # gamma phase first (pwsmooth.ias, hybrid)
            e1 = 1e-3; vg = vt/((beta + 1.5)*e1); th = np.full(L.shape[0], vg)
            for _ in range(500):
                x = np.linalg.solve(FtF + L.T @ (L/th[:, None]), Fty); thn = vg*(e1/2 + np.sqrt(e1**2/4 + (L @ x)**2/(2*vg))); ch = np.linalg.norm(thn - th)/np.linalg.norm(th); th = thn
                if ch < 5e-3: break
        for _ in range(it_max):
            x = np.linalg.solve(FtF + L.T @ (L/th[:, None]), Fty); thn = ((L @ x)**2/2 + vt)/(beta + 1.5); ch = np.linalg.norm(thn - th)/np.linalg.norm(th); th = thn
            if ch < tol: break
        d = L @ x; G = np.sum((F @ x - y)**2)/(2*sig**2) + np.sum(d**2/(2*th) + (beta + 1.5)*np.log(th) + vt/th)
        if best is None or G < best[0]: best = (G, x)
    return best[1]

def cgls(M, b, tol, kmax=2000):
    """CGLS for min |M g - b| from g = 0, stopped when |M g - b| <= tol."""
    g = np.zeros(M.shape[1]); r = b.copy(); q = M.T @ r; p = q.copy(); ns = q @ q
    for _ in range(kmax):
        if np.linalg.norm(r) <= tol or ns == 0: break
        Mp = M @ p; a = ns/(Mp @ Mp); g += a*p; r -= a*Mp; q = M.T @ r; nn = q @ q; p = q + (nn/ns)*p; ns = nn
    return g

def pragliola(F, y, sig, kbar, **kw):
    """Pragliola, Calvetti, Somersalo (2022): dictionary W = [L, C^T] (L: summation of increments, the first coefficient is the value at the
    left end; C: orthonormal discrete cosine transform), as in their 1D deconvolution example; overcomplete.hybrid_ias."""
    import scipy.fft as sf, overcomplete as oc
    n = F.shape[1]; W = np.hstack([np.tril(np.ones((n, n))), sf.idct(np.eye(n), norm="ortho", axis=0)]); A = F @ W/sig
    a, info = oc.hybrid_ias(lambda v: A @ v, lambda r: A.T @ r, np.sum(A**2, 0), y/sig, kbar, **kw); return W @ a, info

def residual_transform(n, zeta=0.25):
    """residual prior transform R = T - S of Xiao & Gelb (2026) for p = 0: periodic first differences minus the concentration factor
    edge detector evaluated at s_{j + zeta}, their (2.23), (2.30), (3.4)."""
    j = np.arange(n); d = j[:, None] - j[None]; k = np.arange(1, n//2 + 1)[:, None, None]*2*np.pi/n
    return np.roll(np.eye(n), 1, 1) - np.eye(n) - 2/n*(np.cos(k*(d + 0.5 + zeta)) - np.cos(k*(d - 0.5 + zeta))).sum(0)

def xiao_gelb(F, y, sig, beta=1.0, vt=1e-4, tol=1e-8, it_max=500, as_printed=False):
    """Xiao & Gelb (2026): R x | theta ~ N(0, D_theta^{-1}) with gamma hyperprior for the precisions, beta = 1 and vt = 1e-4 as in their
    1D tests; block coordinate descent with their updates (2.5) and (2.8). The transform treats the signal as periodic.
    Their (2.8) reads theta_k = eta/((R x)_k^2/2 + 1/vt), which for vt = 1e-4 bounds the precisions by 5e-5 (no regularization, the
    estimate blows up; as_printed=True). The default uses theta_k = eta/((R x)_k^2/2 + vt), the GSBL update with an uninformative
    hyperprior, which matches their statement that vt close to zero removes the influence of the hyperprior."""
    n = F.shape[1]; Rm = residual_transform(n); FtF = F.T @ F/sig**2; Fty = F.T @ y/sig**2; th = np.ones(n); x = np.zeros(n)
    for _ in range(it_max):
        xn = np.linalg.solve(FtF + Rm.T @ (th[:, None]*Rm), Fty); th = (beta - 0.5)/((Rm @ xn)**2/2 + (1/vt if as_printed else vt)); ch = np.linalg.norm(xn - x)/np.linalg.norm(xn); x = xn
        if ch < tol: break
    return x

class Baselines:
    """Other methods for one data set, with parameters that do not use the true signal; tv, tgv, and gpl1 return the estimate and the
    diagnostics of l1solve."""
    def __init__(self, t, F, y, sig, alpha, ell, s0=None):
        s0 = float(np.std(y)) if s0 is None else s0
        n = len(t); self.n, self.F, self.y, self.sig = n, F, y, sig; self.D = np.diff(np.eye(n), axis=0); self.D2 = np.diff(np.eye(n), 2, axis=0)
        self.Ltgv = np.block([[self.D, -np.eye(n - 1)], [np.zeros((n - 2, n)), np.diff(np.eye(n - 1), axis=0)]]); self.A2 = np.hstack([F, np.zeros((F.shape[0], n - 1))])
        self.C = pw.sum_matrix(n); self.K = pw.kernel(t, alpha, ell, s0); self.R = np.linalg.cholesky(F @ self.K @ F.T + sig**2*np.eye(len(y)))
        self.lev, yc = pw.level(F, y)                                                                                    # gpl1 uses the centered data, as the proposed method (pwsmooth, center=True)
        self.Aw = sl.solve_triangular(self.R, F @ self.C, lower=True); self.b = sl.solve_triangular(self.R, yc, lower=True)
    def tv(self, lam): return l1solve(self.F, self.y, self.sig, self.D, np.full(self.n - 1, lam))                     # |F x - y|^2/(2 sig^2) + lam |D x|_1
    def tgv(self, l1, ratio): z, v = l1solve(self.A2, self.y, self.sig, self.Ltgv, np.r_[np.full(self.n - 1, l1), np.full(self.n - 2, ratio*l1)]); return z[:self.n], v
    def gpl1(self, lam):                                                                                             # convex limit (3.11) with the smooth part eliminated
        w, v = l1solve(self.Aw, self.b, 1.0, np.eye(self.n - 1), np.full(self.n - 1, lam))
        return self.K @ (self.F.T @ sl.solve_triangular(self.R.T, self.b - self.Aw @ w, lower=False)) + self.C @ w + self.lev, v
    def discrepancy(self, fun, lo=1e-1, hi=1e4):
        """Morozov's discrepancy principle: the parameter lam with |F x(lam) - y|^2 = m sigma^2, by Brent's method for log(lam)."""
        tau = len(self.y)*self.sig**2; memo = {}
        def g(q):
            if q not in memo: memo[q] = fun(np.exp(q))
            return float(np.sum((self.F @ memo[q][0] - self.y)**2) - tau)
        a, b = np.log(lo), np.log(hi); q = a if g(a) > 0 else b if g(b) < 0 else so.brentq(g, a, b, xtol=1e-3); g(q)
        return memo[q][0], [float(np.exp(q))], memo[q][1]
    def rules(self, NJ=3, delta=None):
        """name -> (estimate, parameters, diagnostics of l1solve); delta: default sd(y), as for the proposed method"""
        delta = float(np.std(self.y)) if delta is None else delta
        n = self.n; lam = float(np.log((n - 1)/NJ)/delta); vt2 = float(pw.rule(2*NJ, delta, n - 1)); vt3 = float(pw.rule(3*NJ, delta, n - 2)); z = np.zeros(2); x1, d1 = self.gpl1(lam)
        return {"TV (discrepancy principle)": self.discrepancy(self.tv), "TGV (discrepancy principle)": self.discrepancy(lambda l: self.tgv(l, 2.0)),
                "hierarchical, second differences (rule)": (ias_diff(self.F, self.y, self.sig, self.D2, 0.5, vt2), [vt2], np.zeros(2)),
                "hierarchical, third differences (rule)": (ias_diff(self.F, self.y, self.sig, np.diff(np.eye(n), 3, axis=0), 0.5, vt3), [vt3], np.zeros(2)),
                "smooth part + l1 (rule)": (x1, [lam], d1), "smooth part + l1 (discrepancy principle)": self.discrepancy(self.gpl1),
                "Xiao & Gelb (residual transform)": (xiao_gelb(self.F, self.y, self.sig), [1e-4], z),
                "Xiao & Gelb (update (2.8) as printed)": (xiao_gelb(self.F, self.y, self.sig, as_printed=True), [1e-4], z)}

R = {}; N0, SIG0 = 128, 0.03; VT0 = pw.rule(3, 1.0, N0); S = 10          # VT0: rule with delta = 1 in units of sd(y); one() multiplies by var(y)
def run_rows(methods, **su):
    """methods: name -> function(t, F, y, truth) -> dict with err, ...; prints one line per realization."""
    rows = {k: [] for k in methods}
    for s in range(S):
        t, F, y, truth = setup(seed=s, **su)
        for k, f in methods.items(): rows[k].append(f(t, F, y, truth))
        print(f"   realization {s}: " + ", ".join(f"{v[-1]['err']:.2f}" for v in rows.values()), flush=True)
    return rows
gp = lambda t, F, y, truth, sig=SIG0: (lambda g: dict(err=rel(g["x"], truth), alpha=g["alpha"], ell=g["ell"]))(pw.gp_only(F, y, sig, t))
if part == "main":
    rows = run_rows({"proposed (rule, two stages)": lambda t, F, y, x: one(t, F, y, x, SIG0, 0.5, VT0)[0],
                     **{f"EB from the first iteration, start {s}": (lambda s: lambda t, F, y, x: one(t, F, y, x, SIG0, 0.5, VT0, mode="eb0_" + s)[0])(s) for s in ("ones", "mode", "hybrid")},
                     "kernel fixed at initial values": lambda t, F, y, x: one(t, F, y, x, SIG0, 0.5, VT0, mode="fixed", alpha=float(np.var(y)), ell=0.5)[0],
                     "GP only (EB)": gp, "jumps only (rule)": lambda t, F, y, x: one(t, F, y, x, SIG0, 0.5, VT0, mode="fixed", alpha=0.0)[0]})
    print(f"main: n = {N0}, sigma = {SIG0}, {S} realizations, rule vt = {VT0:.3e}")
    for k, v in rows.items(): R[k] = collect(v); show(k, R[k])
    R["rule vt"] = float(VT0); R["not converged"] = {k: int(sum(not r.get("conv", True) for r in v)) for k, v in rows.items()}; R["kernel"] = [(r["alpha"], r["ell"]) for r in rows["proposed (rule, two stages)"]]
    R["errors"] = {k: [r["err"] for r in v] for k, v in rows.items()}; R["errors first stage"] = [r["err1"] for r in rows["proposed (rule, two stages)"]]; R["iterations"] = [r["it"] for r in rows["proposed (rule, two stages)"]]
    for s in ("ones", "mode", "hybrid"):
        k = f"EB from the first iteration, start {s}"; eb0 = rows[k]; bad = [i for i, r in enumerate(eb0) if r["found"] < 3 or r["spurious"] > 0]; good = [r["ell"] for i, r in enumerate(eb0) if i not in bad]
        R[k + ": runs that are not clean"] = bad; R[k + ": kernel"] = [(r["alpha"], r["ell"]) for r in eb0]
        print(f"   {k}: runs that are not clean {bad}, their final length scales " + ", ".join(f"{eb0[i]['ell']:.2f}" for i in bad) + (f"; final length scales of the clean runs in [{min(good):.2f}, {max(good):.2f}]" if good else "; no clean run"))
    c = R["proposed (rule, two stages)"]; print(f"   proposed: smooth part err {c['err_smooth']['mean']:.2f} % [{c['err_smooth']['min']:.2f}, {c['err_smooth']['max']:.2f}], jump part err {c['err_jump']['mean']:.2f} % [{c['err_jump']['min']:.2f}, {c['err_jump']['max']:.2f}], largest error of a jump height {c['height_err_max']:.3f}, iterations [{c['it']['min']:.0f}, {c['it']['max']:.0f}], time {c['time']['mean']:.2f} s, alpha [{c['alpha']['min']:.2f}, {c['alpha']['max']:.2f}], ell [{c['ell']['min']:.2f}, {c['ell']['max']:.2f}]; not converged: {R['not converged']}")
elif part == "alt":
    vt1 = pw.rule(3, 1.0, N0, beta=1.0)
    rows = run_rows({"IG(1, 1e-4), two stages": lambda t, F, y, x: one(t, F, y, x, SIG0, 1.0, 1e-4)[0], "beta = 1, vt from the rule, two stages": lambda t, F, y, x: one(t, F, y, x, SIG0, 1.0, vt1)[0]})
    for k, v in rows.items(): R[k] = collect(v); show(k, R[k])
    R["vt for beta = 1"] = float(vt1)
elif part == "init":
    INITS = ((0.5, 0.3), (1.0, 0.5), (0.5, 0.15), (0.5, 1.0), (0.1, 0.5), (2.0, 0.5))
    rows = run_rows({f"alpha0 = {a}, ell0 = {l}": (lambda t, F, y, x, a=a, l=l: one(t, F, y, x, SIG0, 0.5, VT0, alpha0=a, ell0=l)[0]) for a, l in INITS[int(arg)::2]})
    for k, v in rows.items(): R[k] = collect(v); show(k, R[k])
elif part == "oracle":
    VT = np.sort(np.r_[np.logspace(-7, -1, 13), VT0]); jr = int(np.argmin(np.abs(VT - VT0)))
    if arg is not None:                                                                           # two realizations per call
        E = []; FS = []
        for s in (2*int(arg), 2*int(arg) + 1):
            t, F, y, truth = setup(seed=s); D = [one(t, F, y, truth, SIG0, 0.5, v)[0] for v in VT]; E.append([d["err"] for d in D]); FS.append([[d["found"], d["spurious"]] for d in D])
            print(f"   realization {s}: " + ", ".join(f"{e:.2f}" for e in E[-1]), flush=True)
        R = dict(realizations=[2*int(arg), 2*int(arg) + 1], vt=[float(v) for v in VT], err=E, found_spurious=FS)
    else:                                                                                         # collect the files of all realizations
        P = [json.load(open(f"{pre}_oracle_{i}.json")) for i in range(S//2)]; assert all(np.allclose(q["vt"], VT, rtol=1e-12, atol=0) for q in P) and [s for q in P for s in q["realizations"]] == list(range(S))
        E = np.array([e for q in P for e in q["err"]]); FS = np.array([f for q in P for f in q["found_spurious"]], float); jb = int(np.argmin(E.mean(0)))
        R = dict(vt=[float(v) for v in VT], err_mean=[float(e) for e in E.mean(0)], err_min=[float(e) for e in E.min(0)], err_max=[float(e) for e in E.max(0)], found_mean=[float(e) for e in FS[..., 0].mean(0)], spurious_mean=[float(e) for e in FS[..., 1].mean(0)],
                 rule_vt=float(VT0), rule=stats(E[:, jr]), best_common_vt=float(VT[jb]), best_common=stats(E[:, jb]), best_per_realization=stats(E.min(1)), best_vt_per_realization=[float(VT[j]) for j in E.argmin(1)], rule_minus_best_per_realization=stats(E[:, jr] - E.min(1)))
        print(f"oracle: proposed method, {S} realizations; mean error (found, spurious) for vt = " + ", ".join(f"{v:.1e}: {e:.2f} ({f:.2f}, {sp:.2f})" for v, e, f, sp in zip(VT, E.mean(0), FS[..., 0].mean(0), FS[..., 1].mean(0))))
        print(f"   rule (vt = {VT0:.2e}): {R['rule']['mean']:.2f} % [{R['rule']['min']:.2f}, {R['rule']['max']:.2f}]; best common vt = {VT[jb]:.1e}: {R['best_common']['mean']:.2f} %; best vt for every realization: {R['best_per_realization']['mean']:.2f} % [{R['best_per_realization']['min']:.2f}, {R['best_per_realization']['max']:.2f}], "
              f"vt between {min(R['best_vt_per_realization']):.1e} and {max(R['best_vt_per_realization']):.1e}; rule minus best for every realization: {R['rule_minus_best_per_realization']['mean']:.2f} [{R['rule_minus_best_per_realization']['min']:.2f}, {R['rule_minus_best_per_realization']['max']:.2f}] percentage points")
elif part == "rule":
    NJ = int(arg)
    for delta in (0.5, 1.0, 2.0):                                       # in units of sd(y)
        vt = pw.rule(NJ, delta, N0); rows = run_rows({"p": lambda t, F, y, x: one(t, F, y, x, SIG0, 0.5, vt)[0]})["p"]
        k = f"NJ = {NJ}, delta = {delta}"; R[k] = collect(rows); R[k]["vt"] = float(vt); show(k + f" (vt = {vt:.1e})", R[k])
elif part == "noise":
    for sig in (0.006, 0.03, 0.06):
        rows = run_rows({"proposed": lambda t, F, y, x: one(t, F, y, x, sig, 0.5, VT0)[0], "GP only (EB)": lambda t, F, y, x: gp(t, F, y, x, sig),
                         "jumps only (rule)": lambda t, F, y, x: one(t, F, y, x, sig, 0.5, VT0, mode="fixed", alpha=0.0)[0]}, sig=sig)
        R[f"sigma = {sig}"] = {k: collect(v) for k, v in rows.items()}
        for k in rows: show(f"sigma = {sig}: {k}", R[f"sigma = {sig}"][k])
elif part == "grid":
    nn = int(arg); vt = pw.rule(3, 1.0, nn); rows = run_rows({"p": lambda t, F, y, x: one(t, F, y, x, SIG0, 0.5, vt)[0]}, n=nn)["p"]
    R = collect(rows); R["vt"] = float(vt); R["n"] = nn; show(f"n = {nn} (vt = {vt:.1e})", R)
elif part == "signals":
    for name in ("smooth", "piecewise constant"):
        hj = SIGNALS[name][1]
        rows = run_rows({"proposed": lambda t, F, y, x: one(t, F, y, x, SIG0, 0.5, VT0, has_jumps=hj)[0], "GP only (EB)": gp,
                         "jumps only (rule)": lambda t, F, y, x: one(t, F, y, x, SIG0, 0.5, VT0, has_jumps=hj, mode="fixed", alpha=0.0)[0]}, signal=name)
        for v in rows.values():
            for r in v: r.pop("err_smooth", None); r.pop("err_jump", None)
        R[name] = {k: collect(v, hj) for k, v in rows.items()}
        for k in rows: show(f"{name}: {k}", R[name][k])
elif part == "compare":
    E = {}; JF = {}; DH = {}; CE = {}; RES = {}; PAR = {}; STARTS = {}; diag = np.zeros(2); t0 = time.time()
    def add(k, x):                                                                                                               # jumps from the increments of the estimate
        f, sp, dh = jumps(t, np.diff(x)); E.setdefault(k, []).append(rel(x, truth)); JF.setdefault(k, []).append([f, sp]); DH.setdefault(k, []).append(dh); CE.setdefault(k, []).append(cells(t, x, truth))
        RES.setdefault(k, []).append(float(np.sum((F @ x - y)**2)/(len(y)*SIG0**2)))                                                 # |F x - y|^2/(m sigma^2)
    M = int(arg) if arg else N0
    for s in range(S):
        t, F, y, truth = setup(seed=s, m=M); d, r = one(t, F, y, truth, SIG0, 0.5, VT0); add("proposed", r["x"]); add("GP only (limiting case)", pw.gp_only(F, y, SIG0, t)["x"])
        rj = one(t, F, y, truth, SIG0, 0.5, VT0, mode="fixed", alpha=0.0)[1]; add("jumps only (limiting case)", rj["x"]); STARTS.setdefault("proposed", []).append(r.get("start")); STARTS.setdefault("jumps only", []).append(rj.get("start")); RES.setdefault("true signal", []).append(float(np.sum((F @ truth - y)**2)/(len(y)*SIG0**2)))
        for k, (x, par, dg) in Baselines(t, F, y, SIG0, r["alpha"], r["ell"]).rules().items(): add(k, x); PAR.setdefault(k, []).append(par); diag = np.maximum(diag, dg)
        print(f"   realization {s}: " + ", ".join(f"{k.split(' (')[0]} {v[-1]:.2f}" + (f" ({PAR[k][-1][0]:.3g})" if k in PAR else "") for k, v in E.items()) + f"  [{time.time() - t0:.0f} s]", flush=True)
    ours = np.array(E["proposed"]); print(f"compare: n = {N0}, m = {M}, sigma = {SIG0}, {S} realizations; relative l1 errors in percent; jumps from the increments of the estimates")
    for k, v in E.items():
        jf = np.array(JF[k]); hh = [h for q in DH[k] for h in q]; off = np.array([c[0] for c in CE[k]]); sh = np.array([c[1] for c in CE[k]]); ea = np.array([c[2] for c in CE[k]]); ok = (off == 0).all(1); v = np.array(v)
        R[k] = dict(stats(v), median=float(np.median(v)), proposed_better=int(np.sum(ours < v)), found=float(jf[:, 0].mean()), spurious=float(jf[:, 1].mean()), clean=int(np.sum((jf[:, 0] == 3) & (jf[:, 1] == 0))), height_err_mean=float(np.mean(hh)) if hh else float("nan"),
                    right_cell=int((off == 0).sum()), one_cell_off=int((np.abs(off) == 1).sum()), runs_all_right=int(ok.sum()), share_in_one_increment=float(sh.mean()), err_away_from_jumps=float(ea.mean()), err_runs_all_right=float(v[ok].mean()) if ok.any() else None, err_other_runs=float(v[~ok].mean()) if (~ok).any() else None, residual=float(np.mean(RES[k])))
        if k in PAR: R[k]["parameter"] = stats([q[0] for q in PAR[k]])
        print(f"   {k:42s} {R[k]['mean']:5.2f} % [{R[k]['min']:5.2f}, {R[k]['max']:5.2f}], found {R[k]['found']:.2f}/3, spurious {R[k]['spurious']:.2f}, clean {R[k]['clean']:2d}/{S}, heights off by {R[k]['height_err_mean']:.3f}, right cell {R[k]['right_cell']:2d}/{3*S}, share in one increment {R[k]['share_in_one_increment']:.2f}, away from the jumps {R[k]['err_away_from_jumps']:5.2f} %, residual {R[k]['residual']:.2f}"
              + (f", parameter {R[k]['parameter']['mean']:.3g} [{R[k]['parameter']['min']:.3g}, {R[k]['parameter']['max']:.3g}]" if k in PAR else "") + (f", proposed better in {R[k]['proposed_better']}/{S}" if k != "proposed" else ""))
    c = R["proposed"]; print(f"   proposed: all three jumps in the right cell in {c['runs_all_right']}/{S} runs (error {c['err_runs_all_right']:.2f} %, other runs {c['err_other_runs']:.2f} %)")
    R["residual of the true signal"] = float(np.mean(RES["true signal"])); print(f"   residual = |F x - y|^2/(m sigma^2); for the true signal: {R['residual of the true signal']:.2f}")
    R["cost_of_one_cell"] = [float(100*abs(h)/np.abs(setup(seed=0)[3]).sum()) for _, h in JUMPS]; print("   a jump in the neighboring cell alone adds " + ", ".join(f"{c:.2f}" for c in R["cost_of_one_cell"]) + " percentage points to the error (jumps of height " + ", ".join(f"{h:g}" for _, h in JUMPS) + ")")
    print("   initialization with the smallest objective (ones/mode/hybrid):", {k: {u: v.count(u) for u in sorted(set(v))} for k, v in STARTS.items()})
    R = dict(summary=R, starts=STARTS, errors=E, jumps_found_spurious=JF, height_errors=DH, cells_offset_share_erraway=CE, residuals=RES, parameters=PAR, largest_gap=float(diag[0]), largest_residual=float(diag[1])); print(f"   interior-point method: largest relative gap {diag[0]:.1e}, largest relative residual {diag[1]:.1e}")
elif part == "pragliola":
    M = int(arg); K = (3, 10, 30, 100); E = {k: [] for k in K}; I = {k: [] for k in K}
    for s_ in range(S):
        t, F, y, truth = setup(seed=s_, m=M)
        for k in K: x, info = pragliola(F, y, SIG0, k); E[k].append(rel(x, truth)); I[k].append(info)
        print(f"   realization {s_}: " + ", ".join(f"kbar {k}: {E[k][-1]:.2f} ({I[k][-1]['it']} it.)" for k in K), flush=True)
    for k in K: R[f"kbar {k}"] = dict(stats(E[k]), errors=E[k], converged=int(sum(i["converged"] for i in I[k])), iterations=[i["it"] for i in I[k]]); print(f"   kbar {k:3d}: {R[f'kbar {k}']['mean']:.2f} % [{R[f'kbar {k}']['min']:.2f}, {R[f'kbar {k}']['max']:.2f}], converged {R[f'kbar {k}']['converged']}/{S}")
elif part == "tex":                                                                           # rows of the table of the paper
    Cm = {M: json.load(open(f"{pre}_compare_{M}.json"))["summary"] for M in (128, 64, 32)}
    for k in Cm[128]:
        if isinstance(Cm[128][k], dict): print(f"{k:45s} & " + " & ".join(f"{Cm[M][k]['mean']:.2f}" for M in (128, 64, 32)) + r" \\"); R[k] = [Cm[M][k]["mean"] for M in (128, 64, 32)]
elif part == "solver":
    t, F, y, truth = setup(seed=0); n = N0; lam = 13.3; D = np.diff(np.eye(n), axis=0); C = pw.sum_matrix(n); A = np.hstack([F @ np.ones((n, 1)), F @ C, -F @ C]); obj = lambda x: 0.5*np.sum((F @ x - y)**2)/SIG0**2 + lam*np.abs(np.diff(x)).sum()
    def fg(z): r = (A @ z - y)/SIG0; g = A.T @ r/SIG0; g[1:] += lam; return 0.5*r @ r + lam*z[1:].sum(), g
    z = so.minimize(fg, np.zeros(2*n - 1), jac=True, method="L-BFGS-B", bounds=[(None, None)] + [(0, None)]*(2*n - 2), options=dict(maxiter=50000, maxfun=100000, ftol=1e-15, gtol=1e-9)).x; x2 = z[0] + C @ (z[1:n] - z[n:])
    x1, dg = l1solve(F, y, SIG0, D, np.full(n - 1, lam)); R = dict(lam=lam, objective_interior_point=obj(x1), objective_lbfgsb=obj(x2), max_difference=float(np.abs(x1 - x2).max()), err_interior_point=rel(x1, truth), err_lbfgsb=rel(x2, truth), gap=float(dg[0]), residual=float(dg[1]))
    print(f"solver: TV problem with lambda = {lam}, first realization: objective {R['objective_interior_point']:.6f} (interior point) vs {R['objective_lbfgsb']:.6f} (L-BFGS-B, x = c + C (p - q) with p, q >= 0), max difference of the minimizers {R['max_difference']:.1e}, errors {R['err_interior_point']:.3f} / {R['err_lbfgsb']:.3f} %")
elif part == "fig":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "mathtext.fontset": "cm", "font.family": "serif", "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    def save(fig, name): fig.savefig(f"{pre}_{name}.pdf", bbox_inches="tight"); fig.savefig(f"{pre}_{name}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    M = 32; t, F, y, truth = setup(seed=0, m=M); tobs = t[np.arange(N0//(2*M), N0, N0//M)]; d, r = one(t, F, y, truth, SIG0, 0.5, VT0)
    tf = np.linspace(-1, 1, 4065); BLUE, GRAY, DARK, DASH = "#0072B2", "0.45", "0.25", (0, (3, 2)); SIGNAL = lambda q: SM(q) + JP(q)
    # the MAP estimate of the proposed method with its two parts and the data for m = 32 (figure of the paper)
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.1), gridspec_kw=dict(wspace=0.25))
    for a, f0, v, ttl in zip(ax, (SIGNAL, SM, JP), (r["x"], r["xs"], pw.sum_matrix(N0) @ r["w"]), ("signal and data", "smooth part", "jump part")):
        a.plot(tf, f0(tf), color=DARK, lw=1.35, ls=DASH, zorder=3, label="truth"); a.plot(t, v, color=BLUE, lw=1.5, label="MAP estimate"); a.set_title(ttl, fontsize=8); a.set_xlabel("$t$"); a.set_xlim(-1, 1); a.tick_params(labelsize=7, length=2.5)
    ax[0].plot(tobs, y, ".", ms=6, color="#D62728", label="data", zorder=4); ax[2].sharey(ax[1]); ax[2].tick_params(labelleft=False); q = ax[1].get_position(); ax[1].set_position([q.x0 + 0.02, q.y0, q.width, q.height]); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3, handlelength=1.6, columnspacing=1.6, handletextpad=0.5); save(fig, "recon")   # one legend below the three panels
    # estimates of all methods of the table for m = 32 (figure of the paper)
    rules = Baselines(t, F, y, SIG0, r["alpha"], r["ell"]).rules()
    est = [("proposed", r["x"]), ("GP only", pw.gp_only(F, y, SIG0, t)["x"]), ("hierarchical, order 1", one(t, F, y, truth, SIG0, 0.5, VT0, mode="fixed", alpha=0.0)[1]["x"]),
           ("hierarchical, order 2", rules["hierarchical, second differences (rule)"][0]),
           ("variational problem", rules["smooth part + l1 (discrepancy principle)"][0]), ("TV", rules["TV (discrepancy principle)"][0]), ("TGV", rules["TGV (discrepancy principle)"][0]),
           ("residual prior transform", rules["Xiao & Gelb (residual transform)"][0])]
    fig, ax = plt.subplots(2, 4, figsize=(6.6, 3.3), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.08, hspace=0.24)); ax = ax.ravel()   # eight methods (the third-order hierarchical prior is in the table of compare only)
    for a, (lab, x) in zip(ax, est): a.plot(tf, SIGNAL(tf), color=DARK, lw=1.2, ls=DASH, zorder=3, label="truth"); a.plot(t, x, color=BLUE, lw=1.35, label="estimate"); a.set_title(lab, fontsize=7.5, pad=3)
    for a in ax: a.set_xlim(-1, 1); a.set_xticks([-1, -0.5, 0, 0.5, 1]); a.set_xticklabels(["", "$-0.5$", "$0$", "$0.5$", ""]); a.tick_params(labelsize=7, length=2.5)
    for a in ax[4:]: a.set_xlabel("$t$")
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, handlelength=1.6, columnspacing=1.6, handletextpad=0.5)   # one legend below the panels
    def heights(x):                                # jumps of an estimate relative to the true heights: increment over the three cells around a jump minus that of the true smooth part
        dx = np.diff(x); return [float((dx[k - 1:k + 2].sum() - (SM(t[k + 2]) - SM(t[k - 1])))/h) for k, h in ((int(np.searchsorted(t, a)) - 1, h) for a, h in JUMPS)]
    save(fig, "methods"); R = dict(seed=0, m=M, errors={lab: rel(x, truth) for lab, x in est}, relative_jump_heights={lab: heights(x) for lab, x in est}, err_smooth=d["err_smooth"], err_jump=d["err_jump"], found=d["found"], spurious=d["spurious"], alpha=d["alpha"], ell=d["ell"], it=d["it"])
    # error as a function of the scale parameter
    O = json.load(open(pre + "_oracle.json")); fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.0), gridspec_kw=dict(wspace=0.3)); vt = np.array(O["vt"])
    ax[0].fill_between(vt, O["err_min"], O["err_max"], color=BLUE, alpha=0.15, lw=0); ax[0].plot(vt, O["err_mean"], color=BLUE, lw=1.0); ax[0].set_ylabel("relative error (%)", fontsize=8); ax[0].set_ylim(0, None)
    ax[1].plot(vt, O["found_mean"], color=BLUE, lw=1.0, label="found (of 3)"); ax[1].plot(vt, O["spurious_mean"], color="#D55E00", lw=1.0, ls="--", label="spurious"); ax[1].set_ylabel("number of jumps", fontsize=8); ax[1].legend(frameon=False, fontsize=6.5, loc="center left")
    for a in ax: a.set_xscale("log"); a.set_xlabel(r"scale parameter $\vartheta$"); a.axvline(O["rule_vt"], color="0.3", lw=0.6, ls=":"); a.tick_params(labelsize=7, length=2.5)
    ax[0].text(O["rule_vt"]*1.5, 0.06*ax[0].get_ylim()[1], "rule", fontsize=6.5, color="0.3"); save(fig, "rule"); print(R)
elif part == "teaser":                                                                        # figure of the introduction: first realization, m = 32
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "mathtext.fontset": "cm", "font.family": "serif", "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    M = 32; t, F, y, truth = setup(seed=0, m=M); tobs = t[np.arange(N0//(2*M), N0, N0//M)]; d, r = one(t, F, y, truth, SIG0, 0.5, VT0)
    tf = np.linspace(-1, 1, 4065); BLUE, GRAY, DARK, DASH = "#0072B2", "0.45", "0.25", (0, (3, 2)); SIGNAL = lambda q: SM(q) + JP(q)
    est = [("GP prior", pw.gp_only(F, y, SIG0, t)["x"]), ("hierarchical prior", one(t, F, y, truth, SIG0, 0.5, VT0, mode="fixed", alpha=0.0)[1]["x"]), ("proposed", r["x"])]
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 1.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    for a, (lab, x) in zip(ax, est):
        a.plot(t, x, color=BLUE, lw=1.5); a.plot(tf, SIGNAL(tf), color=DARK, lw=1.05, ls=DASH, zorder=3); a.set_title(lab, fontsize=8, pad=3)
        a.text(0.97, 0.91, f"error {rel(x, truth):.1f} %", transform=a.transAxes, fontsize=6.5, color="0.2", ha="right")
    for a in ax: a.set_xlim(-1, 1); a.set_xticks([-1, -0.5, 0, 0.5, 1]); a.set_xticklabels(["", "$-0.5$", "$0$", "$0.5$", ""]); a.tick_params(labelsize=7, length=2.5); a.set_xlabel("$t$"); a.set_ylim(-0.55, 2.0)
    fig.savefig(f"{pre}_teaser.pdf", bbox_inches="tight"); fig.savefig(f"{pre}_teaser.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    R = dict(seed=0, m=M, errors={lab: rel(x, truth) for lab, x in est}); print(R)
json.dump(R, open(f"{pre}_{part}" + (f"_{arg}" if arg else "") + ".json", "w"), indent=1)
