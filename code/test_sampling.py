"""Checks for Section 4 of the paper (sampling); the formulas are numbered as in the draft of 2026-12-06.
 1. Drawing the unknown given the variances: the draw (4.2) (prior draw plus one linear system with S_theta) has the mean (3.5) and
    the covariance matrix Gamma - Gamma A^T S^{-1} A Gamma of (4.1). Exact comparison of the matrices.
 2. Conditional density (4.3) of a variance given its increment, theta^eta exp(-w^2/(2 theta) - (theta/vt)^r) with eta = r beta - 3/2:
    inverse gamma IG(beta + 1/2, vt + w^2/2) for r = -1 and generalized inverse Gaussian for r = 1.
 3. Prior normalization (4.4): theta = t(tau) with t = P^{-1} o Phi follows the hyperprior, and w = sqrt(theta) u follows the marginal
    prior of an increment (Student's t with 2 beta degrees of freedom for the inverse gamma hyperprior). Kolmogorov-Smirnov tests.
 4. The Gibbs sampler (Algorithm 4.1) and the elliptical slice sampler for the prior-normalized posterior (4.5) target the same
    posterior: their posterior means of x and of log(theta) agree within the Monte Carlo error on a small deblurring problem
    (n = m = 10, sigma = 0.2, IG(1, 0.01)). The check takes about one minute; the elliptical slice sampler mixes much more slowly
    than the Gibbs sampler here, so that its Monte Carlo error dominates.
usage: python test_sampling.py"""
import time, numpy as np, scipy.stats as st, scipy.special as sp
import pwsmooth as pw
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- 1. the draw of the unknown
n, m, sig = 12, 8, 0.1; t = np.linspace(-1, 1, n); F = rng.standard_normal((m, n))/np.sqrt(n); K = pw.kernel(t, 0.5, 0.4); C = pw.sum_matrix(n)
th = rng.gamma(1.0, 0.1, n - 1); y = rng.standard_normal(m); Z = np.zeros
Gam = np.block([[K, Z((n, n - 1))], [Z((n - 1, n)), np.diag(th)]]); A = F @ np.hstack([np.eye(n), C]); S = A @ Gam @ A.T + sig**2*np.eye(m)
G = Gam @ A.T @ np.linalg.inv(S); Mlin = np.hstack([np.eye(2*n - 1) - G @ A, -G])                # (x_s, w) = Mlin (x_s^0, w^0, e^0) + G y
cov = Mlin @ np.block([[Gam, Z((2*n - 1, m))], [Z((m, 2*n - 1)), sig**2*np.eye(m)]]) @ Mlin.T; lam = np.linalg.solve(S, y)
print(f"1. S = F Sigma F^T + sigma^2 I: {np.abs(S - (F @ (K + (C*th) @ C.T) @ F.T + sig**2*np.eye(m))).max():.1e};  covariance of the draw vs (4.1): {np.abs(cov - (Gam - G @ A @ Gam)).max():.1e};  "
      f"mean vs (3.5): {np.abs(G @ y - np.r_[K @ F.T @ lam, th*(C.T @ F.T @ lam)]).max():.1e}")

# ---------------------------------------------------------------- 2. conditional of the variances
x = np.logspace(-6, 3, 400); out = []
for beta, vt, w in ((0.5, 1e-3, 0.3), (1.0, 1e-2, 0.0), (2.0, 0.5, 1.5)):
    for r in (-1, 1):
        logp = (r*beta - 1.5)*np.log(x) - w**2/(2*x) - (x/vt)**r
        if r == -1: ref = st.invgamma(beta + 0.5, scale=vt + w**2/2).logpdf(x)
        elif w == 0: ref = st.gamma(beta - 0.5, scale=vt).logpdf(x) if beta > 0.5 else None             # GIG degenerates to a gamma distribution
        else: ref = st.geninvgauss(beta - 0.5, np.sqrt(2/vt)*abs(w), scale=abs(w)*np.sqrt(vt/2)).logpdf(x)
        if ref is not None: k = np.isfinite(ref) & (ref > ref.max() - 300); out.append(np.ptp((logp - ref)[k]))
print(f"2. log of the conditional density minus log density of IG / GIG: constant up to {max(out):.1e} ({len(out)} cases)")

# ---------------------------------------------------------------- 3. prior normalization
def tmap(tau, r, beta, vt):
    """t = P^{-1} o Phi for the gamma (r = 1) and the inverse gamma (r = -1) hyperprior"""
    return vt*sp.gammaincinv(beta, sp.ndtr(tau)) if r == 1 else vt/sp.gammainccinv(beta, sp.ndtr(tau))
N = 200000; tau = rng.standard_normal(N); u = rng.standard_normal(N); out = []
for r, beta, vt in ((-1, 0.5, 1.7e-4), (-1, 1.0, 1e-2), (1, 0.8, 0.5), (1, 2.0, 0.1)):
    th3 = tmap(tau, r, beta, vt); p1 = st.kstest(th3, (st.invgamma(beta, scale=vt) if r == -1 else st.gamma(beta, scale=vt)).cdf).pvalue
    p2 = st.kstest(np.sqrt(th3)*u, st.t(2*beta, scale=np.sqrt(vt/beta)).cdf).pvalue if r == -1 else np.nan; out.append((r, beta, p1, p2))
print("3. p-values of the KS tests (theta; increments): " + ", ".join(f"r = {r}, beta = {b}: {p1:.2f}" + (f"; {p2:.2f}" if r == -1 else "") for r, b, p1, p2 in out))

# ---------------------------------------------------------------- 4. Gibbs vs elliptical slice sampling of the prior-normalized posterior
n = m = 10; sig = 0.2; beta, vt = 1.0, 1e-2; t = np.linspace(-1, 1, n); Ab = np.exp(-0.5*((t[:, None] - t[None])/0.25)**2); F = Ab/Ab.sum(1, keepdims=True)
K = pw.kernel(t, 0.5, 0.4); C = pw.sum_matrix(n); ev, V = np.linalg.eigh(K); L = V*np.sqrt(np.maximum(ev, 0)); FC = F @ C
y = F @ (0.5*np.sin(2*t) + 1.0*(t > 0.1)) + sig*rng.standard_normal(m)
def gibbs(J, burn, rng):
    th = np.full(n - 1, vt); X = np.zeros((J, n)); T = np.zeros((J, n - 1))
    for j in range(J + burn):
        xs0 = L @ rng.standard_normal(n); w0 = np.sqrt(th)*rng.standard_normal(n - 1); e0 = sig*rng.standard_normal(m)            # Algorithm 4.1
        lam = np.linalg.solve(F @ K @ F.T + (FC*th) @ FC.T + sig**2*np.eye(m), y - F @ xs0 - FC @ w0 - e0)
        xs = xs0 + K @ (F.T @ lam); w = w0 + th*(FC.T @ lam); th = (vt + w**2/2)/rng.gamma(beta + 0.5, 1.0, n - 1)
        if j >= burn: X[j - burn] = xs + C @ w; T[j - burn] = np.log(th)
    return np.r_[X.mean(0), T.mean(0)], np.r_[X.std(0), T.std(0)]
def unpack(v): th = tmap(v[2*n - 1:], -1, beta, vt); return L @ v[:n] + C @ (np.sqrt(th)*v[n:2*n - 1]), th                    # the map (4.4)
logl = lambda v: -0.5*np.sum((F @ unpack(v)[0] - y)**2)/sig**2
def ess(J, burn, rng):
    v = rng.standard_normal(3*n - 2); cur = logl(v); X = np.zeros((J, n)); T = np.zeros((J, n - 1))
    for j in range(J + burn):
        nu = rng.standard_normal(len(v)); logy = cur + np.log(rng.uniform()); phi = rng.uniform(0, 2*np.pi); lo, hi = phi - 2*np.pi, phi
        while True:
            prop = v*np.cos(phi) + nu*np.sin(phi); lp = logl(prop)
            if lp > logy: v, cur = prop, lp; break
            if phi < 0: lo = phi
            else: hi = phi
            phi = rng.uniform(lo, hi)
        if j >= burn: X[j - burn], th = unpack(v); T[j - burn] = np.log(th)
    return np.r_[X.mean(0), T.mean(0)], np.r_[X.std(0), T.std(0)]
R = 8; t0 = time.time(); Gs = [gibbs(20000, 1000, np.random.default_rng(100 + i)) for i in range(R)]; tg = time.time() - t0; t0 = time.time(); Es = [ess(100000, 10000, np.random.default_rng(200 + i)) for i in range(R)]; te = time.time() - t0
mg = np.array([g[0] for g in Gs]); me = np.array([e[0] for e in Es]); sd = np.mean([g[1] for g in Gs], 0); diff = mg.mean(0) - me.mean(0); se = np.sqrt(mg.var(0, ddof=1)/R + me.var(0, ddof=1)/R)
print(f"4. posterior means of x ({n} values) and log(theta) ({n - 1} values), {R} chains each: Gibbs (20000 sweeps per chain, {tg:.0f} s in total) vs elliptical slice sampling of the prior-normalized posterior "
      f"(100000 steps per chain, {te:.0f} s); largest difference {np.abs(diff/sd).max():.3f} posterior standard deviations, {np.abs(diff/se).max():.1f} standard errors (from the spread of the chain means)")
print(f"   standard error of the mean relative to the posterior standard deviation, largest value: Gibbs {np.max(mg.std(0, ddof=1)/np.sqrt(R)/sd):.4f}, elliptical slice sampling {np.max(me.std(0, ddof=1)/np.sqrt(R)/sd):.4f}")
