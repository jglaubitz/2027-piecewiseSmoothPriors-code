"""Reference implementation for the paper (1D, linear forward operator). Model:
  x = x_s + C w,  x_s ~ N(0, K),  K_ij = alpha exp(-(t_i - t_j)^2/(2 ell^2)) + s0^2,  w_k | theta_k ~ N(0, theta_k),  theta_k ~ IG(beta, vt),
  y = F x + e,  e ~ N(0, sigma^2 I).
Functions:
  ias      Algorithm 3.1 (IAS) for the inverse gamma hyperprior; eb=True adds the empirical Bayes update of (alpha, ell) of Section 5.1
           at the beginning of every iteration; alpha = 0 gives the limiting case without smooth variation (jump part plus a constant)
  map_eb   the proposed method: IAS with the initial kernel parameters until convergence, then IAS with empirical Bayes updates,
           started from the variances of the first stage (updating the kernel from the first iteration on is not reliable, see
           notes/findings.md)
  rule     scale parameter vt such that the expected number of increments with |w_k| > delta equals NJ (Section 5.2)
  gp_only  limiting case without jump part: GP regression, (alpha, ell) by empirical Bayes
Level of the data (2026-12-20): by default (center=True) ias, map_eb and gp_only subtract the level c_hat = argmin_c |y - c F 1|_2 from the
data (y - c_hat F 1), compute the estimate for the centered data, and add c_hat to x and x_s. The prior of the level is thus N(c_hat, s0^2)
instead of N(0, s0^2), and the estimates are equivariant under shifts of the unknown (code/test_level.py, notes/findings.md). center=False
gives the earlier behavior. The returned objective is that of the centered problem.
Scale of the data (2026-12-06): the method is invariant under a rescaling of the data if vt = rule_data(y, n) (delta = sd(y)) and the
default s0 = sd(y) are used; the search interval for alpha in the empirical Bayes update is relative to var(y).
Unlike ps.py, nothing depends on a global grid.
usage: import pwsmooth   (python pwsmooth.py runs a short self-test)"""
import numpy as np, scipy.linalg as sl, scipy.optimize as so, scipy.stats as st

def kernel(t, alpha, ell, s0=1.0, period=None):
    """period: if given, |t - t'| is replaced by the chordal distance (period/pi) |sin(pi (t - t')/period)| (periodic kernel)."""
    d = t[:, None] - t[None]; d = d if period is None else (period/np.pi)*np.sin(np.pi*d/period); return alpha*np.exp(-0.5*(d/ell)**2) + s0**2
def level(F, y):
    """c_hat = argmin_c |y - c F 1|_2 and the centered data y - c_hat F 1."""
    u = F @ np.ones(F.shape[1]); c = float(u @ y/(u @ u)); return c, y - c*u
def sum_matrix(n, periodic=False):
    """(C w)_i = sum_{k < i} w_k. periodic: n increments (the last one closes the period) whose mean is subtracted, so that the jump part
    is periodic (Remark 4.2 of the conservation-law paper); C is then n x n and still linear in w."""
    if not periodic: return np.tril(np.ones((n, n - 1)), -1)
    return np.tril(np.ones((n, n)), -1) @ (np.eye(n) - np.ones((n, n))/n)

def rule(NJ, delta, n, beta=0.5):
    """vt with (n - 1) P(|w_k| > delta) = NJ; closed form (5.4) of the paper for beta = 1/2 (Cauchy increments)."""
    if beta == 0.5: return 0.5*(delta*np.tan(np.pi*NJ/(2*(n - 1))))**2
    return beta*(delta/st.t(2*beta).isf(NJ/(2*(n - 1))))**2

def loglik(S, y):
    """log N(y; 0, S) without the constant -m log(2 pi)/2."""
    L = np.linalg.cholesky(S); a = sl.solve_triangular(L, y, lower=True); return -0.5*a @ a - np.log(np.diag(L)).sum()

def rule_data(y, n, NJ=3, delta_rel=1.0):
    """the rule of the paper relative to the data: delta = delta_rel * sd(y) (the rule is proportional to delta^2)."""
    return float(np.var(y))*rule(NJ, delta_rel, n)

def _bounds(t, ell_min=None, v=1.0):                                                       # for (log alpha, log ell); alpha relative to v = var(y)
    return ((np.log(v) - 8.0, np.log(v) + 3.0), (np.log(2*np.min(np.diff(t)) if ell_min is None else ell_min), np.log(t[-1] - t[0])))
def _eb(F, y, sig, t, s0, J, q0, ell_min=None, period=None):
    """maximize the marginal likelihood (5.1) over q = (log alpha, log ell); J = (F C) D_theta (F C)^T."""
    base = J + sig**2*np.eye(len(y)); f = lambda q: -loglik(F @ kernel(t, np.exp(q[0]), np.exp(q[1]), s0, period) @ F.T + base, y)
    return so.minimize(f, q0, method="L-BFGS-B", bounds=_bounds(t, ell_min, float(np.var(y)))).x

def ias(F, y, sig, t, beta, vt, alpha=0.5, ell=0.3, s0=None, eb=False, theta0=None, tol=1e-8, it_max=500, eb_from=0, ell_min=None, trace=None, period=None, hybrid=False, center=True):
    """hybrid: before the inverse gamma iterations, IAS with a gamma hyperprior (r = 1, eta1 = 1e-3, scale vt/(2 eta1): a zero increment gets the
    same variance vt/2 as under the inverse gamma hyperprior with beta = 1/2; started at theta = vt/(2 eta1), until the relative change of theta is
    below 5e-3) with the initial kernel parameters (global hybrid IAS of Calvetti, Pragliola, Somersalo 2020); theta0 is then ignored."""
    lev = 0.0
    if center: lev, y = level(F, y)                                                # from here on y is the centered data
    s0 = float(np.std(y)) if s0 is None else s0                                    # level: prior standard deviation = sd(y) by default
    n, m = len(t), len(y); C = sum_matrix(n, period is not None); AJ = F @ C; th = np.ones(C.shape[1]) if theta0 is None else np.broadcast_to(np.array(theta0, float), (C.shape[1],)).copy()
    q = np.log([alpha, ell]) if eb else None
    if hybrid:
        e1 = 1e-3; vg = vt/((beta + 1.5)*e1); th = np.full(C.shape[1], vg); Kh = kernel(t, alpha, ell, s0, period); FKF = F @ Kh @ F.T
        for _ in range(500):
            lam = np.linalg.solve(FKF + (AJ*th) @ AJ.T + sig**2*np.eye(m), y); w = th*(AJ.T @ lam); thn = vg*(e1/2 + np.sqrt(e1**2/4 + w**2/(2*vg))); ch = np.linalg.norm(thn - th)/np.linalg.norm(th); th = thn
            if ch < 5e-3: break
    for it in range(it_max):
        J = (AJ*th) @ AJ.T
        if eb and it >= eb_from: q = _eb(F, y, sig, t, s0, J, q, ell_min, period); alpha, ell = np.exp(q)
        if trace is not None: trace.append((float(alpha), float(ell)))
        K = kernel(t, alpha, ell, s0, period); lam = np.linalg.solve(F @ K @ F.T + J + sig**2*np.eye(m), y)
        xs = K @ (F.T @ lam); w = th*(AJ.T @ lam); thn = (w**2/2 + vt)/(beta + 1.5); ch = np.linalg.norm(thn - th)/np.linalg.norm(th); th = thn
        if it >= max(2, eb_from + 2 if eb else 0) and ch < tol: break
    res = F @ (xs + C @ w) - y; u = F.T @ lam                                                    # objective (3.2) at the result: x_s^T K^-1 x_s = u^T K u
    G = res @ res/(2*sig**2) + 0.5*u @ (K @ u) + np.sum(w**2/(2*th) + (beta + 1.5)*np.log(th) + vt/th)
    return dict(x=xs + C @ w + lev, xs=xs + lev, level=lev, w=w, theta=th, alpha=float(alpha), ell=float(ell), it=it + 1, converged=bool(ch < tol), objective=float(G))

def ias_best(F, y, sig, t, beta, vt, *args, **kw):
    """IAS from three starts: theta = 1, the mode of the inverse gamma hyperprior vt/(beta + 1), and the global hybrid (gamma phase first); returns
    the result with the smallest objective (Remark 3.2); r["start"] says which, listing all starts that tie (start_label)."""
    kw.pop("theta0", None); R = {s: ias(F, y, sig, t, beta, vt, *args, theta0=th0, hybrid=(s == "hybrid"), **kw) for s, th0 in (("ones", None), ("mode", vt/(beta + 1)), ("hybrid", None))}
    s = min(R, key=lambda k: R[k]["objective"]); r = R[s]; r["objectives"] = {k: v["objective"] for k, v in R.items()}
    r["start"] = start_label(r["objectives"]); return r

def start_label(objectives, rtol=1e-8):
    """label of the starts whose objective is within rtol*max(1, |smallest|) of the smallest (ties at rounding level), e.g. "mode+hybrid";
    objectives: dict start -> objective"""
    g = min(objectives.values()); return "+".join(k for k, v in objectives.items() if v - g <= rtol*max(1.0, abs(g)))

def map_eb(F, y, sig, t, beta, vt, alpha0=None, ell0=None, s0=None, tol=1e-8, it_max=500, period=None, center=True):
    """two stages; defaults for the initial kernel parameters: alpha0 = variance of the data, ell0 = a quarter of the length of the domain.
    The first stage (kernel fixed) runs from two initial variances (ias_best); the second stage starts from the variances of the better one."""
    alpha0 = float(np.var(y)) if alpha0 is None else alpha0; ell0 = float(t[-1] - t[0])/4 if ell0 is None else ell0
    r1 = ias_best(F, y, sig, t, beta, vt, alpha0, ell0, s0, tol=tol, it_max=it_max, period=period, center=center)
    r = ias(F, y, sig, t, beta, vt, alpha0, ell0, s0, eb=True, theta0=r1["theta"], tol=tol, it_max=it_max, period=period, center=center); r["it1"] = r1["it"]; r["x1"] = r1["x"]; r["start"] = r1["start"]; return r

def gp_only(F, y, sig, t, alpha=0.5, ell=0.3, s0=None, eb=True, center=True):
    lev = 0.0
    if center: lev, y = level(F, y)
    s0 = float(np.std(y)) if s0 is None else s0
    if eb: alpha, ell = np.exp(_eb(F, y, sig, t, s0, 0.0, np.log([alpha, ell])))
    K = kernel(t, alpha, ell, s0); x = K @ (F.T @ np.linalg.solve(F @ K @ F.T + sig**2*np.eye(len(y)), y))
    return dict(x=x + lev, level=lev, alpha=float(alpha), ell=float(ell))

if __name__ == "__main__":
    import ps                                                       # self-test against the brainstorm code on its deblurring problem
    P = ps.problems()[1]; hp = ps.InvGamma(0.5, rule(3, 0.5, ps.n)); x0, xs0, w0, th0, it0 = ps.ias(ps.Lin(P, ps.gp_cov()), hp, tol=1e-8)
    r = ias(P["F"], P["y"], P["sig"], ps.t, 0.5, rule(3, 0.5, ps.n), s0=1.0, center=False); print(f"ias vs ps.ias: max |x - x0| = {np.abs(r['x'] - x0).max():.1e}, iterations {r['it']} / {it0}")
    print(f"rule: closed form {rule(3, 0.5, 128):.6e}, via Student's t {0.5*(0.5/st.t(1).isf(3/254))**2:.6e}; expected number above delta: {127*2*st.cauchy(scale=np.sqrt(2*rule(3, 0.5, 128))).sf(0.5):.6f}")
