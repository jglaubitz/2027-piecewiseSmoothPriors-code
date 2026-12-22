"""Sensitivity of the CT test (run_ct.py, amplitude a = 0.5) to the parameters of the proposed prior, and empirical Bayes in 2D.
CONFIG: base (N_E = 300, ell = 0.5, alpha = c^2), NE100, NE1000 (rule (6.9) with N_E = 100, 1000), ell0.25, ell1 (length scale), and
eb: alpha and ell from the data, as in 1D (two stages): IAS for (c^2, 0.5); then (alpha, ell) maximize the marginal likelihood of the
data with both parts integrated out for the current variances (eb_step), over ell in a grid (0.1 ... 1.6, 9 values, log-spaced) and alpha by
a bounded scalar search (c^2 e^-6 ... c^2 e^6); IAS again from the current variances; at most 6 rounds, stop when ell does not change and
alpha changes by less than 1 %. The proposed prior and, for the configurations that change the jump prior (base, NE100, NE1000), the jump part alone.
usage: python ct_sensitivity.py OUTDIR CONFIG SEED     (writes OUTDIR/CONFIG_SEED.json; skips an existing file)
       python ct_sensitivity.py OUTDIR collect RESULT.json"""
import sys, os, json, glob, time, numpy as np, scipy.optimize as so
from scipy.linalg import cho_factor
import run_ct as c
CONF = dict(base=(300.0, 0.5), NE100=(100.0, 0.5), NE1000=(1000.0, 0.5), ell0p25=(300.0, 0.25), ell1=(300.0, 1.0), eb=(300.0, 0.5))
def model(y, NE, ell, alpha=None, smooth=True):
    c.NE = NE; M = c.Model(y, smooth=smooth, ell=ell)
    if alpha is not None and smooth: M.Lam *= alpha/M.alpha; M.alpha = alpha; M.C = cho_factor(c.SIG**2*np.diag(1/M.Lam) + M.B.T @ M.B)
    return M
def ias(M, th=None, it_max=300, tol=1e-5):
    th = np.ones(c.q) if th is None else th.copy(); xj = np.zeros(c.n); rhs = c.Ft @ M.Sinv(M.y)
    for it in range(it_max):
        xj, _ = M.solve(th, rhs, xj, 1e-8); thn = M.mode(c.L @ xj); ch = np.linalg.norm(thn - th)/np.linalg.norm(th); th = thn
        if ch < tol: break
    xs = M.xs_of(M.y - c.F @ xj); return dict(x=xs + xj, xs=xs, xj=xj, theta=th, it=it + 1, converged=bool(ch < tol))
def eb_step(y, th, c2, ells=np.geomspace(0.1, 1.6, 9), cache=None):
    """(alpha, ell) maximizing log N(y; 0, alpha F K_ell F^T + F Sigma_j F^T + sigma^2 I) for the current variances theta, where Sigma_j is the
    covariance of the jump part, (L^T D_theta^{-1} L)^{-1} (its null space, the constants, is seen by the data and enters only a constant).
    With T = sigma^2 I + F Sigma_j F^T (independent of alpha, ell), T^{-1} v = (v - F x)/sigma^2 with (F^T F/sigma^2 + L^T D^{-1} L) x = F^T v/sigma^2
    (PCG as in run_ct.py); then the low-rank update alpha B B^T, B = F U Lam^{1/2}, is handled with the eigenvalues of B^T T^{-1} B."""
    import scipy.sparse as sps, scipy.sparse.linalg as spl
    s2 = c.SIG**2; P = (c.Lt @ sps.diags(1/th) @ c.L).tocsc(); cd = float(np.mean(np.asarray(c.F.multiply(c.F).sum(0)).ravel()))/s2
    Mi = spl.splu(P + cd*sps.identity(c.n, format="csc")).solve; A = lambda v: c.Ft @ (c.F @ v)/s2 + P @ v
    Tinv = lambda v: (v - c.F @ c.pcg(A, Mi, c.Ft @ v/s2, np.zeros(c.n), 1e-8)[0])/s2
    Ty = Tinv(y); yTy = float(y @ Ty); best = None; tab = []
    cache = {} if cache is None else cache                  # cache: file name of a json with the finished values of ell (resume after a stop)
    done_ = json.load(open(cache)) if isinstance(cache, str) and os.path.exists(cache) else {}
    for ell in ells:
        if f"{ell:.6g}" in done_:
            v = done_[f"{ell:.6g}"]; tab.append(tuple(v))
            if best is None or v[2] < best[0]: best = (v[2], v[0], v[1])
            continue
        lam, V = np.linalg.eigh(np.exp(-0.5*((c.c1[:, None] - c.c1[None])/ell)**2)); keep = lam > 1e-10*lam.max(); U = np.kron(V[:, keep], V[:, keep]); sl = np.sqrt(np.kron(lam[keep], lam[keep]))
        B = (c.F @ U)*sl; TB = np.column_stack([Tinv(B[:, k]) for k in range(B.shape[1])]); H = B.T @ TB; E, Q = np.linalg.eigh(0.5*(H + H.T)); E = np.maximum(E, 0); h = Q.T @ (B.T @ Ty)
        f = lambda la: 0.5*(np.sum(np.log1p(np.exp(la)*E)) + yTy - np.sum(np.exp(la)*h**2/(1 + np.exp(la)*E)))
        o = so.minimize_scalar(f, bounds=(np.log(c2) - 6, np.log(c2) + 6), method="bounded"); tab.append((float(ell), float(np.exp(o.x)), float(o.fun), int(B.shape[1])))
        if isinstance(cache, str): done_[f"{ell:.6g}"] = list(tab[-1]); json.dump(done_, open(cache, "w"))
        if best is None or o.fun < best[0]: best = (float(o.fun), float(ell), float(np.exp(o.x)))
    return best[1], best[2], tab
if __name__ == "__main__":
    out, cfg = sys.argv[1], sys.argv[2]
    if cfg == "collect":
        R = {}
        for f in sorted(glob.glob(out + "/*_[0-9].json")): d = json.load(open(f)); R.setdefault(d["config"], []).append(d)
        S = {}
        for k, rows in R.items():
            S[k] = dict(realizations=len(rows), proposed=float(np.mean([r["proposed"] for r in rows])), proposed_min=float(min(r["proposed"] for r in rows)), proposed_max=float(max(r["proposed"] for r in rows)), all_converged=bool(all(r["converged"] for r in rows)))
            if "jumps" in rows[0]: S[k].update(jumps=float(np.mean([r["jumps"] for r in rows])), proposed_better_than_jumps=int(sum(r["proposed"] < r["jumps"] for r in rows)))
            if k == "eb" and False: S[k].update(ell=[r["ell"] for r in rows], alpha_over_c2=[round(r["alpha"]/r["scale"]**2, 3) for r in rows], rounds=[r["rounds"] for r in rows], better_than_base=int(sum(r["proposed"] < b["proposed"] for r, b in zip(sorted(rows, key=lambda r: r["seed"]), sorted(R["base"], key=lambda r: r["seed"])))))
            print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in S[k].items()})
        json.dump(dict(summary=S, rows=R), open(sys.argv[3], "w"), indent=1); sys.exit()
    seed = int(sys.argv[3]); f = f"{out}/{cfg}_{seed}.json"
    if os.path.exists(f): sys.exit()
    NE, ell = CONF[cfg]; y = c.data(seed); t0 = time.time(); M = model(y, NE, ell); r = c.ias2(M); D = dict(config=cfg, seed=seed, NE=NE, scale=M.c, amp=c.AMP)
    if cfg == "eb":
        alpha, rounds, hist, sf = M.alpha, 0, [], f + ".state.json"; done = False
        if os.path.exists(sf):                                  # resume after the last finished round
            S = json.load(open(sf)); ell, alpha, hist, rounds, done = S["ell"], S["alpha"], S["hist"], S["rounds"], S["done"]; M = model(y, NE, ell, alpha); r = ias(M, np.array(S["theta"]))
        while not done and rounds < 6:
            rounds += 1; ell1, alpha1, tab = eb_step(y, r["theta"], M.c**2, cache=f + f".round{rounds}.json"); hist.append(tab); done = ell1 == ell and abs(alpha1/alpha - 1) < 0.01; ell, alpha = ell1, alpha1
            print(f"   seed {seed}, round {rounds}: ell {ell:.3g}, alpha/c^2 {alpha/M.c**2:.3g} [{time.time() - t0:.0f} s]", flush=True)
            if not done: M = model(y, NE, ell, alpha); r = ias(M, r["theta"])
            json.dump(dict(ell=ell, alpha=alpha, hist=hist, rounds=rounds, done=done, theta=r["theta"].tolist()), open(sf, "w"))
        D.update(ell=ell, alpha=alpha, rounds=rounds, eb_tables=hist)
    D.update(proposed=c.err(r["x"]), it=r["it"], converged=r["converged"], seconds=time.time() - t0)
    if cfg in ("base", "NE100", "NE1000"): D["jumps"] = c.err(c.ias2(model(y, NE, ell, smooth=False))["x"])
    json.dump(D, open(f, "w"), indent=1); print(cfg, seed, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in D.items() if k not in ("config", "seed")}, flush=True)
