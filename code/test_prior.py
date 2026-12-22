"""Checks of the formulas for the prior (Section 2 of the paper; the conditional means, the covariance, and the marginal likelihood of
check 3 are now used in Sections 3, 4, and 5). Prints the largest deviation of every check.
  1. marginal density of an increment: variance-gamma (gamma hyperprior) and Student's t (inverse gamma hyperprior) vs numerical integration
     (these two densities are no longer stated in the paper)
  2. entries of Sigma_theta = K + C D_theta C^T
  3. conditional mean and covariance of (x_s, w) given theta and y, and the marginal likelihood, vs brute-force Gaussian conditioning
  4. ps.Lin.mean and ps.Lin.loglik vs the same formulas
  5. grid consistency of the gamma hyperprior: two fine increments with shape beta/2 vs one coarse increment with shape beta (KS test)
usage: python test_prior.py"""
import numpy as np, scipy.special as sp, scipy.integrate as si, scipy.stats as st
import ps
rng = np.random.default_rng(0)

# 1. marginals of an increment
def vg(w, beta, vt): a = np.abs(w); return np.sqrt(2/np.pi)/(sp.gamma(beta)*vt**beta)*(a*np.sqrt(vt/2))**(beta - 0.5)*sp.kv(beta - 0.5, np.sqrt(2/vt)*a)
def stu(w, beta, vt): return sp.gamma(beta + 0.5)/(sp.gamma(beta)*np.sqrt(2*np.pi*vt))*(1 + w**2/(2*vt))**(-(beta + 0.5))
def num(w, logpdf):   # integral of N(w; 0, theta) pi(theta) over theta, in u = log theta
    f = lambda u: np.exp(-0.5*np.log(2*np.pi) - 0.5*u - w**2/(2*np.exp(u)) + logpdf(np.exp(u)) + u)
    return si.quad(f, -700, 50, limit=2000, points=[-300, -100, -30, -10, 0, 5])[0]
d1 = max(abs(vg(w, b, v)/num(w, ps.Gamma(b, v).logpdf) - 1) for b in (0.2, 0.8, 1.0, 1.6, 3.0) for v in (0.1, 1.0) for w in (0.05, 0.3, 1.0, 2.5))
d2 = max(abs(stu(w, b, v)/num(w, ps.InvGamma(b, v).logpdf) - 1) for b in (0.5, 1.0, 2.5) for v in (1e-4, 1e-2, 1.0) for w in (0.005, 0.05, 0.3, 1.0))
lap = max(abs(vg(w, 1.0, v) - np.exp(-np.sqrt(2/v)*abs(w))/np.sqrt(2*v)) for v in (0.1, 1.0) for w in (0.05, 0.3, 1.0))
tt = max(abs(stu(w, b, v) - st.t(2*b, scale=np.sqrt(v/b)).pdf(w)) for b in (0.5, 1.0, 2.5) for v in (1e-4, 1.0) for w in (0.005, 0.3, 1.0))
print(f"1. variance-gamma vs quadrature (rel.) {d1:.1e} | Student's t vs quadrature (rel.) {d2:.1e} | beta = 1 vs Laplace {lap:.1e} | vs scipy t(2 beta, scale sqrt(vt/beta)) {tt:.1e}")
print(f"   gamma, beta < 1/2: density at w = 1e-2, 1e-4, 1e-6 for beta = 0.2: " + ", ".join(f"{vg(w, 0.2, 1.0):.3g}" for w in (1e-2, 1e-4, 1e-6)) + "  (grows like |w|^(2 beta - 1))")

# 2., 3. small random problem
n, m, sig = 12, 8, 0.3; t = np.sort(rng.uniform(-1, 1, n)); K = ps.gp_cov(0.5, 0.3, 1.0, t); C = np.tril(np.ones((n, n - 1)), -1)
th = rng.gamma(0.3, size=n - 1); F = rng.standard_normal((m, n)); y = rng.standard_normal(m)
Sig = K + (C*th) @ C.T; E = np.array([[K[i, j] + th[:min(i, j)].sum() for j in range(n)] for i in range(n)])
print(f"2. entries of Sigma_theta: {np.abs(Sig - E).max():.1e}")
S = F @ Sig @ F.T + sig**2*np.eye(m); lam = np.linalg.solve(S, y); G0 = np.block([[K, np.zeros((n, n - 1))], [np.zeros((n - 1, n)), np.diag(th)]]); A = F @ np.hstack([np.eye(n), C])
mean = np.r_[K @ F.T @ lam, th*(C.T @ F.T @ lam)]; cov = G0 - G0 @ A.T @ np.linalg.solve(S, A @ G0)
J = np.block([[G0, G0 @ A.T], [A @ G0, A @ G0 @ A.T + sig**2*np.eye(m)]])          # joint covariance of ((x_s, w), y) given theta
N = 2*n - 1; mean_bf = J[:N, N:] @ np.linalg.solve(J[N:, N:], y); cov_bf = J[:N, :N] - J[:N, N:] @ np.linalg.solve(J[N:, N:], J[N:, :N])
P = np.linalg.inv(G0 + 1e-12*np.eye(N)) + A.T @ A/sig**2; mean_pf = np.linalg.solve(P, A.T @ y/sig**2)                              # precision form
ll = st.multivariate_normal(np.zeros(m), S).logpdf(y); ll_bf = st.multivariate_normal(np.zeros(m), J[N:, N:]).logpdf(y)
print(f"3. conditional mean {np.abs(mean - mean_bf).max():.1e} | covariance {np.abs(cov - cov_bf).max():.1e} | mean vs precision form {np.abs(mean - mean_pf).max():.1e} | "
      f"x-mean {np.abs(Sig @ F.T @ lam - (mean[:n] + C @ mean[n:])).max():.1e} | marginal log-likelihood {abs(ll - ll_bf):.1e}")

# 4. the code used for all results
Pb = ps.problems()[1]; Ks = ps.gp_cov(); lin = ps.Lin(Pb, Ks); th = ps.Gamma(0.8*ps.h, 1.0).quantile(rng.standard_normal(ps.n - 1))
S = Pb["F"] @ (Ks + (ps.C0*th) @ ps.C0.T) @ Pb["F"].T + Pb["sig"]**2*np.eye(ps.n); lam = np.linalg.solve(S, Pb["y"]); xs, w = lin.mean(th)
ll = -0.5*np.linalg.slogdet(S)[1] - 0.5*Pb["y"] @ lam
print(f"4. ps.Lin.mean: x_s {np.abs(xs - Ks @ Pb['F'].T @ lam).max():.1e}, w {np.abs(w - th*(ps.C0.T @ Pb['F'].T @ lam)).max():.1e} | ps.Lin.loglik (up to a constant) {abs(lin.loglik(th) - ll):.1e}")

# 5. grid consistency of the gamma hyperprior
M, beta = 200000, 0.3; fine = (np.sqrt(rng.gamma(beta/2, size=(M, 2)))*rng.standard_normal((M, 2))).sum(1); coarse = np.sqrt(rng.gamma(beta, size=M))*rng.standard_normal(M)
ks = st.ks_2samp(fine, coarse); fine_ig = (np.sqrt(1/rng.gamma(1.0, size=(M, 2)))*rng.standard_normal((M, 2))).sum(1); coarse_ig = np.sqrt(1/rng.gamma(1.0, size=M))*rng.standard_normal(M)
ks_ig = st.ks_2samp(fine_ig/np.sqrt(2), coarse_ig)
print(f"5. gamma: sum of two fine increments vs one coarse increment, KS statistic {ks.statistic:.4f}, p-value {ks.pvalue:.2f} | inverse gamma (beta = 1, same scale, sum rescaled by 1/sqrt 2): KS {ks_ig.statistic:.4f}, p-value {ks_ig.pvalue:.1e}")
