"""Samplers for the deblurring test of the paper (Section 7.1; n = 128, sigma = 0.03, m = 32, 64, or 128 observations, noise realization SEED).
Posterior: proposed prior with the inverse gamma hyperprior (beta = 1/2, vartheta from the rule with N_J = 3, delta = sd(y)), level s0 = sd(y); the kernel
parameters are fixed to the values of the MAP estimate (two-stage empirical Bayes). As in pwsmooth (center=True), the level
c_hat = argmin_c |y - c F 1|_2 is subtracted from the data; the samplers work with the centered data and c_hat is added to the stored draws of x.
SAMPLER: gibbs    Algorithm 4.1 (joint draw of smooth part and increments by Matheron's rule, then the variances)
         seq      as gibbs, but smooth part and increments are drawn one after the other (componentwise updates as in Horst et al.)
         mwg      as gibbs, but the variances by one random-walk Metropolis step for log(theta_k) (Section 4.2; step sizes adapted during burn-in)
         ess, nuts   prior-normalized posterior with elliptical slice sampling / NUTS (Hoffman & Gelman, Algorithm 6; unit mass matrix).
                     Not in the paper; results of 2026-12-06 in notes/findings.md.
With "periodic", the prior is periodic as well: periodic kernel and N increments whose mean is subtracted (pwsmooth.sum_matrix).
ess and nuts are implemented for the non-periodic test only. The first quarter of each chain is burn-in; at most NSTORE (default 100000) draws per chain are stored (single precision).
A trailing argument "periodic" selects the periodic variant of the test (setup_periodic; not in the paper).
usage: python run_sampling.py OUTPREFIX chain SAMPLER CHAIN NITER [TMAX] [M] [SEED] [NSTORE]   (writes OUTPREFIX_SAMPLER_CHAIN.npz; stops after TMAX seconds)
       python run_sampling.py OUTPREFIX check                  (gradient and transformation checks for the prior-normalized posterior)
       python run_sampling.py OUTPREFIX summary RESULTPREFIX   (diagnostics of all chains OUTPREFIX_*.npz, also those of run_horst.py; RESULTPREFIX.json and figure)
       python run_sampling.py OUTPREFIX mean M SEED [NITER]    (posterior mean by the Gibbs sampler, 2 chains, realization SEED; OUTPREFIX_mean_M_SEED.json)
       python run_sampling.py OUTPREFIX mean M                 (merges the realizations found: OUTPREFIX_mean_M.json)
This file is also imported by run_horst.py (setup, diagnostics)."""
import sys, json, time, glob, numpy as np
from scipy import special as sp
from scipy.linalg import cho_factor, cho_solve
import pwsmooth as pw
import os; INIT = os.environ.get("PS_INIT", "prior")          # initial variances of the chains (run_chain); PS_INIT=lognormal reproduces the runs until 2026-12-21
N, SIG, BETA = 128, 0.03, 0.5; VT = None; CODE = {"gibbs": 1, "seq": 2, "mwg": 3, "ess": 4, "nuts": 5}
SM = lambda t: 0.6*np.sin(1.5*np.pi*t) + 0.4*t**2; JP = lambda t: 1.0*(t > -0.45) - 1.6*(t > 0.25) + 0.7*(t > 0.6); JUMPS = (-0.45, 0.25, 0.6)

SMP = lambda t: 0.6*np.sin(np.pi*t) + 0.3*np.cos(2*np.pi*t); JPP = lambda t: 1.0*(t > -0.45) - 1.6*(t > 0.26) + 0.6*(t > 0.6); JUMPSP = (-0.45, 0.26, 0.6)
def setup_periodic(m=128, seed=0, n=N, sig=SIG, width=0.04, refine=32):
    """periodic variant of the deblurring test (not in the paper; check for the comparison with Horst et al., whose prior is periodic):
    2-periodic signal SMP + JPP, grid t_i = -1 + 2 i/n, periodic Gaussian blur of the same width, data from a 32 times finer grid (seeds 3000 + SEED)"""
    fun = lambda t: SMP(t) + JPP(t); t = -1 + 2*np.arange(n)/n; d = (t[:, None] - t[None] + 1) % 2 - 1; A = np.exp(-0.5*(d/width)**2); F = A/A.sum(1, keepdims=True)
    tf = -1 + 2*np.arange(n*refine)/(n*refine); df = (t[:, None] - tf[None] + 1) % 2 - 1; Kf = np.exp(-0.5*(df/width)**2); clean = (Kf @ fun(tf))/Kf.sum(1)
    y = clean + sig*np.random.default_rng(3000 + seed).standard_normal(n); idx = np.arange(n//(2*m), n, n//m); return t, F[idx], y[idx], fun(t)
def setup(m=32, seed=0, n=N, sig=SIG, width=0.04, refine=32, periodic=False):
    """deblurring test as in run_deblurring.py: grid, forward operator (m x n), data, truth on the grid"""
    if periodic: return setup_periodic(m, seed, n, sig, width, refine)
    fun = lambda t: SM(t) + JP(t); t = np.linspace(-1, 1, n); A = np.exp(-0.5*((t[:, None] - t[None])/width)**2); F = A/A.sum(1, keepdims=True)
    tf = np.linspace(-1, 1, (n - 1)*refine + 1); wq = np.full(len(tf), tf[1] - tf[0]); wq[[0, -1]] *= 0.5
    Kf = np.exp(-0.5*((t[:, None] - tf[None])/width)**2)*wq; clean = (Kf @ fun(tf))/Kf.sum(1)
    y = clean + sig*np.random.default_rng(1000 + seed).standard_normal(n); idx = np.arange(n//(2*m), n, n//m); return t, F[idx], y[idx], fun(t)
def err(x, truth): return float(100*np.abs(x - truth).sum()/np.abs(truth).sum())
def sample_err(A, truth):
    """mean and standard deviation of the relative l1 errors (in percent) of the individual draws (rows of A)"""
    e = 100*np.abs(A - truth).sum(1)/np.abs(truth).sum(); return float(e.mean()), float(e.std())

class Problem:
    """data and matrices for the samplers; kernel parameters from the MAP estimate (two-stage empirical Bayes)"""
    def __init__(self, m=32, seed=0, periodic=False):
        """periodic: periodic test and the periodic version of the prior (periodic kernel with period 2; N increments with their mean subtracted)"""
        self.m, self.seed, self.periodic = m, seed, periodic; self.t, self.F, self.y0, self.truth = setup(m, seed, periodic=periodic); per = 2.0 if periodic else None; self.level, self.y = pw.level(self.F, self.y0)
        global VT; self.C = pw.sum_matrix(N, periodic); self.P = self.C.shape[1]; self.vt = VT = pw.rule_data(self.y, self.P + 1); self.s0 = float(np.std(self.y))
        self.map = pw.map_eb(self.F, self.y0, SIG, self.t, BETA, self.vt, period=per)             # rule with delta = sd(y), level s0 = sd(y) (default of pwsmooth)
        K = pw.kernel(self.t, self.map["alpha"], self.map["ell"], self.s0, per); ev, V = np.linalg.eigh(K); keep = ev > 1e-12*ev.max()
        self.L = V[:, keep]*np.sqrt(ev[keep]); self.R = self.L.shape[1]                                                  # K = L L^T up to 1e-12
        self.FL, self.FC, self.FK = self.F @ self.L, self.F @ self.C, self.F @ K; self.FKF = self.FK @ self.F.T; self.I = np.eye(m); self.S1 = cho_factor(self.FKF + SIG**2*self.I)

# ---------------------------------------------------------------- Gibbs-type samplers (Section 4 of the paper)
def gauss_joint(p, th, rng):
    """joint draw of smooth part and increments given the variances (Matheron's rule, eq. (4.2))"""
    xs0 = p.L @ rng.standard_normal(p.R); w0 = np.sqrt(th)*rng.standard_normal(p.P)
    lam = np.linalg.solve(p.FKF + (p.FC*th) @ p.FC.T + SIG**2*p.I, p.y - p.F @ xs0 - p.FC @ w0 - SIG*rng.standard_normal(p.m)); return xs0 + p.FK.T @ lam, w0 + th*(p.FC.T @ lam)
def gauss_seq(p, th, w, rng):
    """smooth part given the increments, then increments given the smooth part (each by Matheron's rule)"""
    xs0 = p.L @ rng.standard_normal(p.R); xs = xs0 + p.FK.T @ cho_solve(p.S1, p.y - p.FC @ w - p.F @ xs0 - SIG*rng.standard_normal(p.m)); w0 = np.sqrt(th)*rng.standard_normal(p.P)
    return xs, w0 + th*(p.FC.T @ np.linalg.solve((p.FC*th) @ p.FC.T + SIG**2*p.I, p.y - p.F @ xs - p.FC @ w0 - SIG*rng.standard_normal(p.m)))

# ---------------------------------------------------------------- prior-normalized posterior (not in the paper)
def theta_map(tau):
    """theta = t(tau) for the inverse gamma hyperprior and log t'(tau)"""
    th = VT/np.where(tau > 0, sp.gammaincinv(BETA, sp.ndtr(-np.abs(tau))), sp.gammainccinv(BETA, sp.ndtr(-np.abs(tau))))
    logp = BETA*np.log(VT) - sp.gammaln(BETA) - (BETA + 1)*np.log(th) - VT/th; return th, -0.5*tau**2 - 0.5*np.log(2*np.pi) - logp
def split(p, z): return z[:p.R], z[p.R:p.R + p.P], z[p.R + p.P:]
def to_x(p, z): us, u, tau = split(p, z); th, _ = theta_map(tau); return p.L @ us, np.sqrt(th)*u, th
def loglik(p, z): us, u, tau = split(p, z); th, _ = theta_map(tau); r = p.FL @ us + p.FC @ (np.sqrt(th)*u) - p.y; return -0.5*(r @ r)/SIG**2
def logp_grad(p, z):
    us, u, tau = split(p, z); th, ldt = theta_map(tau); s = np.sqrt(th); r = p.FL @ us + p.FC @ (s*u) - p.y; h = -(p.FC.T @ r)/SIG**2
    lp = -0.5*(r @ r)/SIG**2 - 0.5*(z @ z); g = np.concatenate([-(p.FL.T @ r)/SIG**2 - us, h*s - u, h*u*0.5*np.exp(ldt - 0.5*np.log(th)) - tau])
    if not (np.isfinite(lp) and np.all(np.isfinite(g))): return -np.inf, np.zeros_like(z)
    return lp, g
def nuts_step(f, z, lp, g, eps, rng, max_depth=10):
    r0 = rng.standard_normal(len(z)); joint0 = lp - 0.5*(r0 @ r0); logu = joint0 + np.log(rng.uniform()); nfe = [0]
    def leap(z, r, g, e): r = r + 0.5*e*g; z = z + e*r; l, g = f(z); nfe[0] += 1; return z, r + 0.5*e*g, l, g
    def build(z, r, g, v, j):
        if j == 0:
            z1, r1, l1, g1 = leap(z, r, g, v*eps); jt = l1 - 0.5*(r1 @ r1); jt = jt if np.isfinite(jt) else -np.inf
            return z1, r1, g1, z1, r1, g1, z1, l1, g1, int(logu <= jt), logu < jt + 1000, min(1.0, np.exp(min(0.0, jt - joint0))), 1
        zm, rm, gm, zp, rp, gp, z1, l1, g1, n1, s1, a1, na1 = build(z, r, g, v, j - 1)
        if s1:
            if v == -1: zm, rm, gm, _, _, _, z2, l2, g2, n2, s2, a2, na2 = build(zm, rm, gm, v, j - 1)
            else: _, _, _, zp, rp, gp, z2, l2, g2, n2, s2, a2, na2 = build(zp, rp, gp, v, j - 1)
            if n2 > 0 and rng.uniform() < n2/(n1 + n2): z1, l1, g1 = z2, l2, g2
            a1 += a2; na1 += na2; s1 = s2 and (zp - zm) @ rm >= 0 and (zp - zm) @ rp >= 0; n1 += n2
        return zm, rm, gm, zp, rp, gp, z1, l1, g1, n1, s1, a1, na1
    zm = zp = z; rm = rp = r0; gm = gp = g; n = 1; s = True; j = 0; a = 0.0; na = 1
    while s and j < max_depth:
        v = 1 if rng.uniform() < 0.5 else -1
        if v == -1: zm, rm, gm, _, _, _, z1, l1, g1, n1, s1, a, na = build(zm, rm, gm, v, j)
        else: _, _, _, zp, rp, gp, z1, l1, g1, n1, s1, a, na = build(zp, rp, gp, v, j)
        if s1 and rng.uniform() < min(1.0, n1/n): z, lp, g = z1, l1, g1
        n += n1; s = s1 and (zp - zm) @ rm >= 0 and (zp - zm) @ rp >= 0; j += 1
    return z, lp, g, a/na, j, nfe[0]

# ---------------------------------------------------------------- one chain
def run_chain(p, name, ch, niter, tmax=1e9, nstore=100000, init=None):
    """init: initial variances; "prior" (default, INIT): draws from the inverse gamma hyperprior; "lognormal": vartheta exp(2 z) (used until 2026-12-21)"""
    init = init or INIT
    rng = np.random.default_rng([CODE[name], ch, p.m, p.seed, int(p.periodic)]); burn = niter//4; thin = max(1, -(-(niter - burn)//nstore)); ns = -(-(niter - burn)//thin)
    X = np.empty((ns, N), np.float32); LT = np.empty((ns, p.P), np.float32); W = np.empty((ns, p.P), np.float32); k = 0
    th = p.vt/rng.gamma(BETA, size=p.P) if init == "prior" else p.vt*np.exp(2*rng.standard_normal(p.P)); w = np.zeros(p.P); z = rng.standard_normal(p.R + 2*p.P); step = np.ones(p.P); acc = np.zeros(p.P); f = lambda z: logp_grad(p, z); t0 = time.time()
    if name == "nuts":
        lp, g = f(z); eps = 1.0
        for _ in range(60):                                                 # initial step size: acceptance of one leapfrog step near 1/2
            r = rng.standard_normal(len(z)); r1 = r + 0.5*eps*g; l1, g1 = f(z + eps*r1); r1 = r1 + 0.5*eps*g1; a = l1 - 0.5*(r1 @ r1) - lp + 0.5*(r @ r)
            if np.isfinite(a) and a > np.log(0.5): break
            eps *= 0.5
        mu = np.log(10*eps); Hb = 0.0; leb = 0.0; depth = []; nfes = 0
    elif name == "ess": ll = loglik(p, z)
    for it in range(niter):
        if name in ("gibbs", "mwg", "seq"):
            xs, w = gauss_joint(p, th, rng) if name != "seq" else gauss_seq(p, th, w, rng)
            if name == "mwg":                                               # random walk for psi = log(theta), density (4.4) of the paper
                psi = np.log(th); b = p.vt + 0.5*w**2; prop = psi + step*rng.standard_normal(p.P); ok = np.log(rng.uniform(size=p.P)) < -(BETA + 0.5)*(prop - psi) - b*(np.exp(-prop) - np.exp(-psi)); th = np.exp(np.where(ok, prop, psi))
                if it < burn: step *= np.exp((ok - 0.44)/np.sqrt(it + 1.0))
                else: acc += ok
            else: th = (p.vt + 0.5*w**2)/rng.gamma(BETA + 0.5, size=p.P)
        elif name == "ess":
            nu = rng.standard_normal(len(z)); lu = ll + np.log(rng.uniform()); a = rng.uniform(0, 2*np.pi); lo, hi = a - 2*np.pi, a
            while True:
                z1 = z*np.cos(a) + nu*np.sin(a); l1 = loglik(p, z1)
                if l1 > lu: z, ll = z1, l1; break
                if a < 0: lo = a
                else: hi = a
                a = rng.uniform(lo, hi)
        else:
            z, lp, g, al, j, nfe = nuts_step(f, z, lp, g, eps, rng)
            if it < burn: Hb = (1 - 1/(it + 11))*Hb + (0.8 - al)/(it + 11); le = mu - np.sqrt(it + 1)/0.05*Hb; eta = (it + 1)**-0.75; leb = eta*le + (1 - eta)*leb; eps = np.exp(le) if it < burn - 1 else np.exp(leb)
            else: depth.append(j); nfes += nfe
        if it >= burn and (it - burn) % thin == 0:
            if name in ("ess", "nuts"): xs, w, th = to_x(p, z)
            X[k] = xs + p.C @ w + p.level; LT[k] = np.log(th); W[k] = w; k += 1
        if time.time() - t0 > tmax: break
    info = dict(sampler=name, chain=ch, m=p.m, seed=p.seed, periodic=p.periodic, iterations=it + 1, planned=niter, burn=burn, thin=thin, seconds=time.time() - t0)
    if name == "mwg": info["acceptance"] = float(acc.mean()/max(1, it + 1 - burn))
    if name == "nuts": info.update(step_size=float(eps), mean_depth=float(np.mean(depth)) if depth else None, max_depth_share=float(np.mean(np.array(depth) == 10)) if depth else None, gradients_per_iteration=nfes/max(1, len(depth)))
    return dict(X=X[:k], LT=LT[:k], W=W[:k], info=info)

# ---------------------------------------------------------------- diagnostics
def rhat_ess(X, block=8):
    """X: chains x draws x d. split-Rhat and effective sample size (Geyer's initial monotone sequence, as in Stan; no rank normalization)"""
    c0, n0, d = X.shape; h = n0//2; rhat = np.empty(d); ess = np.empty(d)
    for b0 in range(0, d, block):
        Y = np.concatenate([X[:, :h, b0:b0 + block], X[:, h:2*h, b0:b0 + block]], 0).astype(float); c, n = Y.shape[:2]; W = Y.var(1, ddof=1).mean(0); B = n*Y.mean(1).var(0, ddof=1)
        rhat[b0:b0 + block] = np.sqrt(((n - 1)/n*W + B/n)/W); Z = Y - Y.mean(1, keepdims=True); nf = 1 << int(np.ceil(np.log2(2*n))); f = np.fft.rfft(Z, nf, axis=1); acov = np.fft.irfft(f*np.conj(f), nf, axis=1)[:, :n]/n
        vp = (n - 1)/n*W + B/n; rho = 1 - (W - acov.mean(0)*n/(n - 1))/vp
        for k in range(Y.shape[2]):
            r = rho[:, k]; pairs = r[0:2*(n//2):2] + r[1:2*(n//2):2]; neg = np.flatnonzero(pairs < 0); kk = neg[0] if len(neg) else len(pairs); pp = np.minimum.accumulate(pairs[:kk])
            ess[b0 + k] = min(c*n/max(-1 + 2*pp.sum(), 1e-12) if kk else c*n, c*n*np.log10(c*n))
    return rhat, ess
def post_seconds(i): return i["seconds"]*(1 - i["burn"]/i["iterations"])               # time after burn-in (uniform cost per iteration)

if __name__ == "__main__":
    pre, part = sys.argv[1], sys.argv[2]; np.seterr(all="ignore")                      # overflow in rejected NUTS trajectories is handled in logp_grad
    if part == "check":
        p = Problem(); rng = np.random.default_rng(0); z = rng.standard_normal(p.R + 2*p.P); lp, g = logp_grad(p, z); d = rng.standard_normal(len(z)); e = 1e-6
        print("rank of the kernel factor", p.R, " dimension", len(z)); print("directional derivative: analytic %.8e, central difference %.8e" % (g @ d, (logp_grad(p, z + e*d)[0] - logp_grad(p, z - e*d)[0])/(2*e)))
        tau = np.linspace(-6, 6, 13); th, ldt = theta_map(tau); print("cdf of theta at t(tau) minus Phi(tau):", np.max(np.abs(sp.gammaincc(BETA, VT/th) - sp.ndtr(tau))))
        print("log t' analytic minus central difference:", np.max(np.abs(ldt - np.log((theta_map(tau + 1e-5)[0] - theta_map(tau - 1e-5)[0])/2e-5))))
    elif part == "chain":
        a = sys.argv[3:]; name, ch, niter = a[0], int(a[1]), int(a[2]); tmax = float(a[3]) if len(a) > 3 else 1e9; m = int(a[4]) if len(a) > 4 else 32; seed = int(a[5]) if len(a) > 5 else 0; nstore = int(a[6]) if len(a) > 6 else 100000
        r = run_chain(Problem(m, seed, "periodic" in a), name, ch, niter, tmax, nstore); np.savez(f"{pre}_{name}_{ch}.npz", X=r["X"], LT=r["LT"], W=r["W"], info=json.dumps(r["info"])); print(r["info"], flush=True)
    elif part == "summary":
        res = sys.argv[3]; out = dict(samplers={}); ref = None; keepX = {}; p = None
        for name in ("gibbs", "seq", "mwg", "horst", "horstjoint", "ess", "nuts"):
            fs = sorted(f for f in glob.glob(f"{pre}_{name}_[0-9]*.npz") if ".state." not in f)
            if not fs: continue
            D = [np.load(f) for f in fs]; inf = [json.loads(str(d["info"])) for d in D]; nd = min(len(d["X"]) for d in D); X = np.array([d["X"][:nd] for d in D]); LT = np.array([d["LT"][:nd] for d in D]); W = np.array([d["W"][:nd] for d in D])
            if p is None: p = Problem(inf[0]["m"], inf[0]["seed"], inf[0].get("periodic", False)); out.update(m=p.m, seed=p.seed, periodic=p.periodic, alpha=p.map["alpha"], ell=p.map["ell"], vartheta=p.vt, rank=int(p.R), map_error=err(p.map["x"], p.truth))
            assert all(i["m"] == p.m and i["seed"] == p.seed for i in inf)
            rx, ex = rhat_ess(X); rt, et = rhat_ess(LT); tot = float(sum(post_seconds(i) for i in inf)); sweeps = float(sum(i["iterations"] - i["burn"] for i in inf))
            A = X.reshape(-1, N).astype(float); mean = A.mean(0); sd = A.std(0); lo, hi = np.quantile(A, [0.025, 0.975], axis=0); keepX[name] = (mean, lo, hi, sd, (np.abs(W.reshape(-1, W.shape[2])) > 0.25).mean(0))
            if ref is None and name == "gibbs": ref = (mean, sd)
            o = dict(chains=len(D), iterations=int(np.mean([i["iterations"] for i in inf])), complete=bool(all(i["iterations"] == i["planned"] for i in inf)), thin=int(inf[0]["thin"]), stored_draws_per_chain=int(nd),
                     seconds_per_chain=float(np.mean([i["seconds"] for i in inf])), ms_per_iteration=float(1e3*np.mean([i["seconds"]/i["iterations"] for i in inf])),
                     rhat_x_max=float(rx.max()), rhat_logtheta_max=float(rt.max()), ess_x_min=float(ex.min()), ess_x_median=float(np.median(ex)), ess_logtheta_min=float(et.min()), ess_logtheta_median=float(np.median(et)),
                     iterations_per_ess_x_max=float(sweeps/ex.min()), iterations_per_ess_x_median=float(sweeps/np.median(ex)), iterations_per_ess_logtheta_max=float(sweeps/et.min()),
                     ess_x_min_per_second=float(ex.min()/tot), ess_x_median_per_second=float(np.median(ex)/tot), ess_logtheta_min_per_second=float(et.min()/tot),
                     mean_error=err(mean, p.truth), coverage95=float(np.mean((lo <= p.truth) & (p.truth <= hi))), width95=float(np.mean(hi - lo)))
            if ref is not None and name in ("seq", "mwg", "ess", "nuts"): o["max_diff_to_gibbs_in_sd"] = float(np.max(np.abs(mean - ref[0])/ref[1]))
            for k in ("acceptance", "step_size", "mean_depth", "max_depth_share", "gradients_per_iteration", "lambda_h_mean", "ess_lambda_h"):
                if k in inf[0] and inf[0][k] is not None: o[k] = float(np.mean([i[k] for i in inf]))
            if "LAM" in D[0]:                                                # strength parameter of the smooth part in the model of Horst et al.
                LAM = np.array([d["LAM"][:nd] for d in D])[:, :, None]; rl, el = rhat_ess(np.log(LAM)); o.update(lambda_h_mean=float(LAM.mean()), rhat_lambda_h=float(rl[0]), ess_lambda_h=float(el[0]))
            out["samplers"][name] = o; print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}, flush=True); del X, LT, W, A, D
        json.dump(out, open(res + ".json", "w"), indent=1); np.savez(pre + "_summary.npz", t=p.t, truth=p.truth, **{f"{k}_{q}": v[i] for k, v in keepX.items() for i, q in enumerate(("mean", "lo", "hi", "sd", "pj"))})
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "mathtext.fontset": "cm", "font.family": "serif", "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
        if "gibbs" not in keepX: sys.exit()
        # posterior mean and 95 % intervals: proposed prior (gibbs) and, if its chains are present, the model of Horst et al. (horstjoint); figure of the paper
        t = p.t; tf = np.linspace(-1, 1, 4065); SMf, JPf, JMP = (SMP, JPP, JUMPSP) if p.periodic else (SM, JP, JUMPS); show = [("gibbs", "proposed prior")] + ([("horstjoint", "model of Horst et al.")] if "horstjoint" in keepX else [])
        fig, ax = plt.subplots(1, len(show), figsize=(6.6, 2.3), sharey=True, squeeze=False, gridspec_kw=dict(wspace=0.12)); ax = ax[0]
        for a, (k, ttl) in zip(ax, show):
            mean, lo, hi = keepX[k][:3]; a.fill_between(t, lo, hi, color="#0072B2", alpha=0.25, lw=0, label="95% interval"); a.plot(tf, SMf(tf) + JPf(tf), color="0.45", lw=0.9, label="truth"); a.plot(t, mean, color="#0072B2", lw=1.0, label="posterior mean")
            a.set_title(ttl, fontsize=8); a.set_xlabel("$t$"); a.set_xlim(-1, 1); a.set_xticks([-1, -0.5, 0, 0.5, 1]); a.tick_params(labelsize=7, length=2.5)
        fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=3, handlelength=1.6, columnspacing=1.6, handletextpad=0.5)   # one legend below the panels
        fig.savefig(res + ".pdf", bbox_inches="tight"); fig.savefig(res + ".png", dpi=200, bbox_inches="tight")
    elif part == "mean":
        m = int(sys.argv[3])
        if len(sys.argv) > 4:
            seed = int(sys.argv[4]); niter = int(sys.argv[5]) if len(sys.argv) > 5 else 100000; p = Problem(m, seed, "periodic" in sys.argv); t0 = time.time(); X = np.array([run_chain(p, "gibbs", ch, niter, nstore=25000)["X"] for ch in (0, 1)])
            rx, ex = rhat_ess(X); A = X.reshape(-1, N).astype(float); mean = A.mean(0); lo, hi = np.quantile(A, [0.025, 0.975], axis=0)
            row = dict(m=m, seed=seed, iterations=niter, seconds=time.time() - t0, alpha=p.map["alpha"], ell=p.map["ell"], map_error=err(p.map["x"], p.truth), mean_error=err(mean, p.truth), sample_error=sample_err(A, p.truth)[0], sample_error_sd=sample_err(A, p.truth)[1], mean_error_chains=[err(x.astype(float).mean(0), p.truth) for x in X],
                       rhat_x_max=float(rx.max()), ess_x_min=float(ex.min()), coverage95=float(np.mean((lo <= p.truth) & (p.truth <= hi))), width95=float(np.mean(hi - lo)))
            json.dump(row, open(f"{pre}_mean_{m}_{seed}.json", "w"), indent=1); np.save(f"{pre}_mean_{m}_{seed}.npy", np.c_[mean, lo, hi]); print(row, flush=True)
        else:
            rows = [json.load(open(f)) for f in sorted(glob.glob(f"{pre}_mean_{m}_[0-9]*.json"), key=lambda f: int(f.split("_")[-1][:-5]))]; out = dict(m=m, realizations=len(rows), rows=rows)
            for k in ("map_error", "mean_error", "sample_error", "coverage95", "width95", "rhat_x_max", "ess_x_min"): v = np.array([r[k] for r in rows]); out[k] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
            json.dump(out, open(f"{pre}_mean_{m}.json", "w"), indent=1); print({k: v for k, v in out.items() if k != "rows"})
