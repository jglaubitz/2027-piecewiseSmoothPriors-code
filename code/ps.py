"""Piecewise-smooth prior x = x_s + C0 w (smooth GP part + jump part) for 1D linear inverse problems: shared pieces.
Design session, brainstorm 2026-12-04 (not part of the conservation-law paper).

Model (one time level, n point values on [-1, 1], spacing h):
  y = F x + e,  e ~ N(0, sig^2 I)
  x = x_s + C0 w,  x_s ~ N(0, Sigma_s),  Sigma_s = alpha K_ell + s0^2 11^T  (SE kernel plus an unknown constant)
  w_k | theta_k ~ N(0, theta_k)  (k = 1..n-1; w_k = jump between t_k and t_k+1),  theta_k ~ pi_theta  (hyperprior)
Hyperpriors (class interface): logpdf, quantile (prior normalization theta = Q(zeta), zeta ~ N(0,1)), exact conditional
theta | w (if available), IAS step (mode of theta | w).
"""
import numpy as np, scipy.special as sp, scipy.linalg as sl

n = 128; t = np.linspace(-1, 1, n); h = t[1] - t[0]
truth = 0.6*np.sin(1.5*np.pi*t) + 0.4*t**2 + 1.0*(t > -0.45) - 1.6*(t > 0.25) + 0.7*(t > 0.6)
C0 = np.tril(np.ones((n, n - 1)), -1)                     # (C0 w)_i = sum_{k < i} w_k
JUMPS = [int(np.argmax(t > a)) - 1 for a in (-0.45, 0.25, 0.6)]   # indices k of the true jumps (between t_k and t_k+1)

def blur(width):
    A = np.exp(-0.5*((t[:, None] - t[None])/width)**2); return A/A.sum(1, keepdims=True)

def problems():
    """the two test problems of ias_demo.py (same noise realizations)."""
    rng = np.random.default_rng(1); P = []
    for name, F, sig in (("denoising", np.eye(n), 0.08), ("deblurring", blur(0.04), 0.01)):
        P.append(dict(name=name, F=F, sig=sig, y=F @ truth + sig*rng.standard_normal(n)))
    return P

def gp_cov(alpha=0.5, ell=0.3, s0=1.0, tt=None):
    tt = t if tt is None else tt
    return alpha*np.exp(-0.5*((tt[:, None] - tt[None])/ell)**2) + s0**2*np.ones((len(tt), len(tt)))

# ------------------------------------------------------------------ hyperpriors
def _gig(p, a, b, rng):
    """GIG(p, a, b), density ~ th^(p-1) exp(-(a th + b/th)/2), vectorized over b (p, a scalars)."""
    from scipy.stats import geninvgauss
    b = np.maximum(np.asarray(b, float), 1e-300); out = np.empty_like(b); s = np.sqrt(a*b); big = s >= 0.1
    if big.any(): out[big] = geninvgauss.rvs(p, s[big], random_state=rng)*np.sqrt(b[big]/a)
    todo = np.where(~big)[0]
    if p < 0:                                             # small b: inverse-gamma proposal IG(-p, b/2), accept with exp(-a th/2)
        while len(todo):
            c = (b[todo]/2)/rng.gamma(-p, size=len(todo)); ok = np.log(rng.uniform(size=len(todo))) < -a*c/2; out[todo[ok]] = c[ok]; todo = todo[~ok]
    else:                                                 # small b, p > 0: gamma proposal Gamma(p, 2/a), accept with exp(-b/(2 th))
        while len(todo):
            c = rng.gamma(p, 2/a, size=len(todo)); ok = np.log(rng.uniform(size=len(todo))) < -b[todo]/(2*np.maximum(c, 1e-300)); out[todo[ok]] = c[ok]; todo = todo[~ok]
    return out

class Gamma:
    """theta ~ Gamma(beta, scale vt) (generalized gamma with r = 1). beta = b h gives a grid-independent prior (variance-gamma process)."""
    r = 1
    def __init__(s, beta, vt): s.beta, s.vt = float(beta), float(vt)
    def logpdf(s, th): return (s.beta - 1)*np.log(th) - th/s.vt - sp.gammaln(s.beta) - s.beta*np.log(s.vt)
    def log_quantile(s, z):
        z = np.asarray(z, float); p = sp.ndtr(z); g = np.where(z < 0, sp.gammaincinv(s.beta, p), sp.gammainccinv(s.beta, sp.ndtr(-z)))
        lg = np.where(g > 1e-280, np.log(np.maximum(g, 1e-300)), (sp.log_ndtr(z) + sp.gammaln(s.beta + 1))/s.beta)   # small-p asymptotics
        return lg + np.log(s.vt)
    def quantile(s, z): return np.exp(np.maximum(s.log_quantile(z), -700))
    def cond(s, w2, K, rng): return _gig(s.beta - K/2, 2/s.vt, w2, rng)
    def ias(s, w2, K): eta = s.beta - K/2 - 1; return s.vt*(eta/2 + np.sqrt(eta**2/4 + w2/(2*s.vt)))
    def __repr__(s): return f"Gamma(beta={s.beta:.4g}, vt={s.vt:.3g})"

class InvGamma:
    """theta ~ IG(beta, vt), density ~ th^(-beta-1) exp(-vt/th) (generalized gamma with r = -1)."""
    r = -1
    def __init__(s, beta, vt): s.beta, s.vt = float(beta), float(vt)
    def logpdf(s, th): return -(s.beta + 1)*np.log(th) - s.vt/th - sp.gammaln(s.beta) + s.beta*np.log(s.vt)
    def log_quantile(s, z):
        z = np.asarray(z, float); g = np.where(z < 0, sp.gammainccinv(s.beta, sp.ndtr(z)), sp.gammaincinv(s.beta, sp.ndtr(-z)))
        return np.log(s.vt) - np.log(np.maximum(g, 1e-300))
    def quantile(s, z): return np.exp(np.minimum(s.log_quantile(z), 700))
    def cond(s, w2, K, rng): return (s.vt + np.asarray(w2)/2)/rng.gamma(s.beta + K/2, size=np.shape(w2))
    def ias(s, w2, K): return (np.asarray(w2)/2 + s.vt)/(s.beta + 1 + K/2)
    def __repr__(s): return f"InvGamma(beta={s.beta:.4g}, vt={s.vt:.3g})"

class GenGamma:
    """theta ~ GG(r, beta, vt), r > 0: (theta/vt)^r ~ Gamma(beta). No closed-form conditional (Metropolis-within-Gibbs)."""
    def __init__(s, r, beta, vt): s.r, s.beta, s.vt = float(r), float(beta), float(vt)
    def logpdf(s, th): return np.log(s.r) - sp.gammaln(s.beta) - np.log(s.vt) + (s.r*s.beta - 1)*np.log(th/s.vt) - (th/s.vt)**s.r
    def log_quantile(s, z): return np.log(s.vt) + Gamma(s.beta, 1.0).log_quantile(z)/s.r
    def quantile(s, z): return np.exp(np.maximum(s.log_quantile(z), -700))
    cond = None
    def ias(s, w2, K, iters=60):
        """mode of theta | w: minimize w2/(2 th) + (K/2 - r beta + 1) log th + (th/vt)^r (Newton in log th)."""
        u = np.log(np.maximum(Gamma(s.beta, s.vt).ias(w2, K), 1e-300)); c = K/2 - s.r*s.beta + 1
        u = np.clip(u, -690, 50)
        for _ in range(iters):                            # f(u) is convex in u = log theta: damped Newton
            e = np.exp(u); g = -w2/(2*e) + c + s.r*(e/s.vt)**s.r; H = w2/(2*e) + s.r**2*(e/s.vt)**s.r; u = np.clip(u - np.clip(g/np.maximum(H, 1e-12), -5, 5), -690, 50)
        return np.exp(u)
    def __repr__(s): return f"GenGamma(r={s.r:g}, beta={s.beta:.4g}, vt={s.vt:.3g})"

class HalfCauchy:
    """horseshoe: theta = tau^2 lambda^2, lambda ~ C+(0, 1); density of theta ~ th^(-1/2) / (1 + th/tau^2).
    Exact Gibbs with the auxiliary variables of Makalic & Schmidt (2016): lambda^2 | nu, w ~ IG((K+1)/2, 1/nu + w2/(2 tau^2)),
    nu | lambda ~ IG(1, 1 + 1/lambda^2). tau = c h gives a Cauchy process in the limit h -> 0."""
    r = None
    def __init__(s, tau): s.tau = float(tau)
    def logpdf(s, th): return -np.log(np.pi*s.tau) - 0.5*np.log(th) - np.log1p(th/s.tau**2)
    def log_quantile(s, z): return 2*np.log(s.tau) + 2*np.log(np.tan(np.pi*sp.ndtr(np.asarray(z, float))/2))
    def quantile(s, z): return np.exp(np.clip(s.log_quantile(z), -700, 700))
    def cond(s, w2, K, rng, nu):
        lam2 = (1/nu + np.asarray(w2)/(2*s.tau**2))/rng.gamma((K + 1)/2, size=np.shape(w2)); nu = (1 + 1/lam2)/rng.gamma(1.0, size=np.shape(w2))
        return s.tau**2*lam2, nu
    def ias(s, w2, K):
        w2 = np.asarray(w2); c = (K + 1)*s.tau**2 - w2; return (-c + np.sqrt(c**2 + 4*(K + 3)*w2*s.tau**2))/(2*(K + 3))
    def __repr__(s): return f"HalfCauchy(tau={s.tau:.3g})"

# ------------------------------------------------------------------ Gaussian conditional, marginal likelihood
class Lin:
    """precomputed matrices of one problem for a given GP covariance."""
    def __init__(s, P, Sig_s):
        s.F, s.y, s.sig = P["F"], P["y"], P["sig"]; s.Sig_s = Sig_s; s.Ls = np.linalg.cholesky(Sig_s + 1e-10*np.eye(n))
        s.AJ = s.F @ C0; s.Ss = s.F @ Sig_s @ s.F.T + s.sig**2*np.eye(n)
    def S(s, th): return s.Ss + (s.AJ*th) @ s.AJ.T
    def loglik(s, th):
        L = np.linalg.cholesky(s.S(th)); a = sl.solve_triangular(L, s.y, lower=True); return -np.log(np.diag(L)).sum() - 0.5*a @ a
    def draw(s, th, rng, S=None):
        """exact draw of (x_s, w) | theta, y (Matheron update)."""
        L = np.linalg.cholesky(s.S(th) if S is None else S); xs0 = s.Ls @ rng.standard_normal(n); w0 = np.sqrt(th)*rng.standard_normal(n - 1)
        r = s.y - s.F @ xs0 - s.AJ @ w0 - s.sig*rng.standard_normal(n); lam = sl.cho_solve((L, True), r)
        return xs0 + s.Sig_s @ (s.F.T @ lam), w0 + th*(s.AJ.T @ lam)
    def mean(s, th):
        lam = np.linalg.solve(s.S(th), s.y); return s.Sig_s @ (s.F.T @ lam), th*(s.AJ.T @ lam)

def ias(lin, hp, theta0=None, it_max=2000, tol=1e-9):
    """IAS: alternate conditional mean of (x_s, w) | theta and the theta-step of the hyperprior."""
    th = np.full(n - 1, 1.0) if theta0 is None else theta0.copy()
    for it in range(it_max):
        xs, w = lin.mean(th); thn = np.maximum(hp.ias(w**2, 1), 0.0); ch = np.linalg.norm(thn - th)/max(np.linalg.norm(th), 1e-300); th = thn
        if it > 2 and ch < tol: break
    return xs + C0 @ w, xs, w, th, it + 1

# ------------------------------------------------------------------ diagnostics
def ess_rhat(X):
    """rank-normalized split R-hat and bulk ESS (Vehtari et al. 2021). X: (chains, draws) or (chains, draws, d). Returns arrays over d."""
    X = np.asarray(X, float)
    if X.ndim == 2: X = X[..., None]
    C, N, d = X.shape; N2 = N//2; Y = np.concatenate([X[:, :N2], X[:, N2:2*N2]], 0); M = 2*C
    from scipy.stats import rankdata, norm
    R = rankdata(Y.reshape(M*N2, d), axis=0).reshape(M, N2, d); Z = norm.ppf((R - 3/8)/(M*N2 + 1/4))
    cm, cv = Z.mean(1), Z.var(1, ddof=1); W = cv.mean(0); B = N2*cm.var(0, ddof=1); vp = (N2 - 1)/N2*W + B/N2
    rh = np.sqrt(vp/np.maximum(W, 1e-300)); f = np.fft.rfft(Z - cm[:, None], n=2*N2, axis=1); ac = np.fft.irfft(f*np.conj(f), axis=1)[:, :N2]/N2
    acm = ac.mean(0); rho = 1 - (W - acm)/vp; rho[0] = 1.0
    ess = np.empty(d)
    for j in range(d):
        if not np.isfinite(vp[j]) or vp[j] < 1e-300 or W[j] < 1e-300: ess[j] = np.nan; continue
        P = rho[:-1:2, j] + rho[1::2, j]; s = 0.0; prev = np.inf
        for p_ in P:
            if p_ <= 0: break
            p_ = min(p_, prev); s += p_; prev = p_
        ess[j] = M*N2/max(-1 + 2*s, 1e-12)
    return ess, rh
