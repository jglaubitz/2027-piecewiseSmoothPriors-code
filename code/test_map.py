"""Checks for Section 3 of the paper (MAP estimation by the IAS algorithm). Prints the result of every check.
  1. update of the unknown: (x_s, w) from ps.Lin.mean satisfies the optimality conditions of the objective G for fixed theta
  2. update of the variances: closed forms for the gamma and the inverse gamma hyperprior vs numerical minimization of the scalar problem
  3. objective G along the iterations of ps.ias for a gamma hyperprior with r beta < 3/2 (beta = 0.8h), a gamma hyperprior with
     r beta > 3/2 (beta = 1.6), and two inverse gamma hyperpriors
  4. the iterates (w, theta) coincide with those of the standard IAS algorithm for the increments alone, where the smooth part is
     treated as correlated noise with covariance F K F^T + sigma^2 I
  5. dependence of the limit on the initial variances theta0 (theta0 = 1, theta0 = vt, theta0 = 1e-2)
  6. gamma hyperprior with beta -> 3/2 (eta -> 0+): the increments of the IAS limit approach the minimizer of the l1-penalized problem
     min_w (F C w - y)^T (F K F^T + sigma^2 I)^-1 (F C w - y)/2 + sqrt(2/vt) |w|_1 (total variation of the jump part plus a quadratic
     penalty of the smooth part); cf. Calvetti, Somersalo, Strang, Inverse Problems 35 (2019), Theorem 3.7
G(x_s, w, theta) = |F(x_s + C w) - y|^2/(2 sigma^2) + x_s^T K^-1 x_s/2 + sum_k [w_k^2/(2 theta_k) + (theta_k/vt)^r - eta log theta_k],
eta = r beta - 3/2. For x_s = K F^T lam the second term equals lam^T F K F^T lam/2, so that K^-1 is never formed.
For the gamma hyperprior with eta < 0, ps.Gamma.ias returns exactly zero for small increments (cancellation). The objective is
therefore evaluated with the same update in a cancellation-free form, theta = (w^2/2)/(sqrt(eta^2/4 + w^2/(2 vt)) - eta/2).
usage: python test_map.py"""
import numpy as np, scipy.linalg as sl, scipy.optimize as so, ps
np.seterr(divide="ignore", invalid="ignore"); h = ps.h; rel = lambda x: 100*np.abs(x - ps.truth).sum()/np.abs(ps.truth).sum()
HP = {"gamma(0.8h, 1)": ps.Gamma(0.8*h, 1.0), "gamma(1.6, 1/64)": ps.Gamma(1.6, 1/64), "inv. gamma(1, 1e-4)": ps.InvGamma(1.0, 1e-4),
      "inv. gamma(1/2, 0.01 (h/2)^2)": ps.InvGamma(0.5, 0.01*(h/2)**2)}
rpar = lambda hp: (1.0 if isinstance(hp, ps.Gamma) else -1.0)

def hyper(hp, th):
    """sum_k (theta_k/vt)^r - eta log theta_k."""
    r = rpar(hp); eta = r*hp.beta - 1.5
    return float(np.sum((th/hp.vt)**r - eta*np.log(th)))

def G(lin, hp, lam, w, th):
    """objective at x_s = K F^T lam and the given (w, theta); 0/0 = 0 in w_k^2/theta_k."""
    q = np.where((w == 0) & (th == 0), 0.0, w**2/(2*th))
    return float(lin.sig**2*(lam @ lam)/2 + lam @ ((lin.Ss - lin.sig**2*np.eye(ps.n)) @ lam)/2 + q.sum()) + hyper(hp, th)

def stable(hp, w2, th):
    """the update of the variances without cancellation (gamma hyperprior with eta < 0); otherwise th itself."""
    if not (isinstance(hp, ps.Gamma) and hp.beta < 1.5): return th
    eta = hp.beta - 1.5; return (w2/2)/(np.sqrt(eta**2/4 + w2/(2*hp.vt)) - eta/2)

def run(lin, hp, th0=None, it_max=2000, tol=1e-9, track=False):
    """ps.ias, with the objective after every update of the variances."""
    th = np.full(ps.n - 1, 1.0) if th0 is None else th0.copy(); Gs, W, T = [], [], []
    for it in range(it_max):
        lam = np.linalg.solve(lin.S(th), lin.y); xs = lin.Sig_s @ (lin.F.T @ lam); w = th*(lin.AJ.T @ lam)
        thn = np.maximum(hp.ias(w**2, 1), 0.0); ch = np.linalg.norm(thn - th)/max(np.linalg.norm(th), 1e-300); th = thn
        Gs.append(G(lin, hp, lam, w, stable(hp, w**2, th))); W.append(w); T.append(th)
        if it > 2 and ch < tol: break
    return (xs + ps.C0 @ w, xs, w, th, Gs) + ((W, T) if track else ())

rng = np.random.default_rng(0); P = ps.problems()
print("1. optimality conditions of the update of the unknown (max abs residual; random theta)")
for p in P:
    lin = ps.Lin(p, ps.gp_cov()); th = np.exp(rng.uniform(-12, 2, ps.n - 1)); xs, w = lin.mean(th); res = lin.F @ (xs + ps.C0 @ w) - lin.y
    print(f"   {p['name']:11s} x_s: {np.abs(xs + lin.Sig_s @ (lin.F.T @ res)/lin.sig**2).max():.1e}   w: {np.abs(w + th*(lin.AJ.T @ res)/lin.sig**2).max():.1e}")

print("2. closed-form updates of the variances vs numerical minimization in log theta (max rel. deviation over w = 1e-3 ... 3)")
for name in ("gamma(1.6, 1/64)", "inv. gamma(1, 1e-4)", "inv. gamma(1/2, 0.01 (h/2)^2)"):
    hp = HP[name]; r = rpar(hp); eta = r*hp.beta - 1.5; dev = 0.0
    for w in np.logspace(-3, np.log10(3), 25):
        f = lambda u: w**2/(2*np.exp(u)) + (np.exp(u)/hp.vt)**r - eta*u
        u = so.minimize_scalar(f, bracket=(-30, 0, 10), tol=1e-14).x; dev = max(dev, abs(np.exp(u)/float(hp.ias(w**2, 1)) - 1))
    print(f"   {name:30s} {dev:.1e}")
w = 0.3; hp = HP["gamma(0.8h, 1)"]; eta = hp.beta - 1.5
print(f"   gamma(0.8h, 1): eta = {eta:.3f} < 0; scalar objective at w = 0 for theta = 1e-10, 1e-100, 1e-300: " + ", ".join(f"{t/hp.vt - eta*np.log(t):.0f}" for t in (1e-10, 1e-100, 1e-300)))

print("3. objective after each update of the variances (theta0 = 1)")
for p in P:
    lin = ps.Lin(p, ps.gp_cov())
    for name, hp in HP.items():
        x, xs, w, th, Gs = run(lin, hp); fin = [g for g in Gs if np.isfinite(g)]; mono = all(b <= a + 1e-9*abs(a) for a, b in zip(fin, fin[1:]))
        print(f"   {p['name']:11s} {name:30s} it {len(Gs):3d}  err {rel(x):5.2f} %  zero variances {int((th == 0).sum()):3d}/{ps.n - 1}  min theta > 0: {th[th > 0].min():.1e}  "
              f"G: " + ", ".join(f"{g:.1f}" for g in Gs[:6]) + f" ... {Gs[-1]:.1f}  non-increasing: {mono}  smallest |w|: {np.abs(w).min():.1e}")

print("4. iterates vs standard IAS for the increments with the smooth part as correlated noise (max abs deviation over all iterations)")
for p in P:
    lin = ps.Lin(p, ps.gp_cov()); Lc = np.linalg.cholesky(lin.Ss); Ft = sl.solve_triangular(Lc, lin.AJ, lower=True); yt = sl.solve_triangular(Lc, lin.y, lower=True)
    for name, hp in HP.items():
        _, _, _, _, Gs, W, T = run(lin, hp, track=True); th = np.full(ps.n - 1, 1.0); dw = dt = 0.0
        for k in range(len(W)):
            w = th*(Ft.T @ np.linalg.solve((Ft*th) @ Ft.T + np.eye(ps.n), yt)); th = np.maximum(hp.ias(w**2, 1), 0.0)
            dw = max(dw, np.abs(w - W[k]).max()); dt = max(dt, np.abs(th - T[k]).max())
        print(f"   {p['name']:11s} {name:30s} w: {dw:.1e}   theta: {dt:.1e}")

print("5. dependence on the initial variances")
for p in P:
    lin = ps.Lin(p, ps.gp_cov())
    for name, hp in HP.items():
        out = []
        for lab, t0 in (("1", 1.0), ("vt", hp.vt), ("1e-2", 1e-2)):
            x, xs, w, th, Gs = run(lin, hp, th0=np.full(ps.n - 1, t0)); out.append(f"theta0 = {lab}: err {rel(x):5.2f} %, jumps {int((np.abs(w) > 0.05).sum()):2d}, G {Gs[-1]:.2f}, it {len(Gs)}")
        print(f"   {p['name']:11s} {name:30s} " + " | ".join(out))

print("6. gamma hyperprior, beta = 3/2 + eps: IAS limit vs the minimizer w_l1 of the l1-penalized reduced problem (vt = 1/64)")
vt = 1/64; lam1 = np.sqrt(2/vt); N = ps.n - 1
for p in P:
    lin = ps.Lin(p, ps.gp_cov()); Lc = np.linalg.cholesky(lin.Ss); Ft = sl.solve_triangular(Lc, lin.AJ, lower=True); yt = sl.solve_triangular(Lc, lin.y, lower=True)
    def fg(z):                                             # w = z[:N] - z[N:], both parts nonnegative
        r = Ft @ (z[:N] - z[N:]) - yt; g = Ft.T @ r; return 0.5*r @ r + lam1*z.sum(), np.concatenate([g + lam1, lam1 - g])
    z = so.minimize(fg, np.zeros(2*N), jac=True, method="L-BFGS-B", bounds=[(0, None)]*(2*N), options=dict(maxiter=20000, maxfun=40000, ftol=1e-15, gtol=1e-10)).x
    wl = z[:N] - z[N:]; g = Ft.T @ (Ft @ wl - yt); act = np.abs(wl) > 1e-8
    kkt = max(np.abs(g[act] + lam1*np.sign(wl[act])).max() if act.any() else 0.0, max(np.abs(g[~act]).max() - lam1, 0.0) if (~act).any() else 0.0)
    print(f"   {p['name']:11s} l1 problem: {int(act.sum())} nonzero increments, KKT residual {kkt:.1e} (lambda = {lam1:.2f})")
    for eps in (1e-1, 1e-2, 1e-3):
        x, xs, w, th, Gs = run(lin, ps.Gamma(1.5 + eps, vt), it_max=20000, tol=1e-11)
        print(f"      eps = {eps:.0e}: max |w - w_l1| = {np.abs(w - wl).max():.2e}, rel. l1 difference = {np.abs(w - wl).sum()/np.abs(wl).sum():.2e}, iterations {len(Gs)}")
