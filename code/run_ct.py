"""Limited-angle CT test of the paper (Section 7.2): MAP estimation and sampling in two dimensions (Section 6).
Phantom (with amplitude a of the smooth variation) and data as in fig_tests.py: 64 x 64 pixels, 60 view angles 0, 2, ..., 118 degrees, 91 detector positions (m = 5460), 2 % noise,
data from the phantom on 512 x 512 pixels; noise realization SEED uses the random seed 9 + SEED (SEED = 0 is the data of fig_tests.py).
Forward operator for inference: sparse matrix of the same line integrals (bilinear interpolation) on the 64 x 64 grid.
Prior (Section 6): x = x_s + x_j; x_s ~ N(0, alpha G (x) G), squared exponential kernel, truncated eigendecomposition; x_j through its
increments with one variance per increment, inverse gamma hyperprior with beta = 1/2; the increments are those of the invertible one-dimensional
increment matrix along every row and column (the first pixel counts as an increment from zero; q = 2n).
Parameters (no ground truth is used): image scale c = sd of the scaled back-projection a F^T y with a = argmin |y - a F F^T y|;
alpha = c^2, ell = 0.5 (a quarter of the domain; empirical Bayes is not implemented in 2D); rule (6.9) with delta = c and N_E = 300.
Methods: proposed, its isotropic variant (Remark 6.1; same expected share of pixels with a jump), both without smooth part ("jumps"), GP only
(fixed kernel as in the proposed prior, and with alpha, ell from the evidence), TGV (discrepancy principle, and best parameter on a grid).
Options (anywhere on the command line): amp=A (amplitude a of the smooth variation of the phantom, default 0.5), iso (isotropic variant for the chains),
move=N (chains: N single-pixel moves per sweep, see pixel_moves).
usage: python run_ct.py OUTPREFIX one SEED        (one noise realization: proposed, isotropic variant, both without smooth part, GP only, TGV;
                                                   resumable; OUTPREFIX_aAMP_sSEED.json, and .npz with the estimates for SEED = 0)
       python run_ct.py OUTPREFIX gp SEED         (after part one: GP only with kernel parameters from the evidence)
       python run_ct.py OUTPREFIX collect RESULTPREFIX   (summary over the realizations of every amplitude; RESULTPREFIX_amp.json)
       python run_ct.py OUTPREFIX chain CHAIN NSWEEP [TMAX]   (Gibbs sampler for the proposed prior, realization 0; resumable; OUTPREFIX_chain_CHAIN.npz)
       python run_ct.py OUTPREFIX trace RESULTPREFIX     (trace plots of the chains at three pixels: center, and largest R-hat in the left and right half; RESULTPREFIX_trace.{pdf,png,json,npz})
       python run_ct.py OUTPREFIX post RESULTPREFIX MAPNPZ  (diagnostics and figures from the chains and the estimates in the .npz file of part one, SEED = 0)"""
import sys, os, json, time, numpy as np, scipy.sparse as sps, scipy.sparse.linalg as spl, scipy.ndimage as ndi
from scipy.linalg import cho_factor, cho_solve
import pwsmooth as pw
N1, NF, ND, REL, BETA, NE = 64, 512, 91, 0.02, 0.5, 300.0; ANG = np.arange(0, 120, 2.0); n = N1*N1; AMP = 0.5; ISO = "iso" in sys.argv; MOVE = 0
for _a in [a for a in sys.argv if a.startswith(("amp=", "move=")) or a == "iso"]:
    if _a.startswith("amp="): AMP = float(_a[4:])
    if _a.startswith("move="): MOVE = int(_a[5:])
    sys.argv.remove(_a)
def phantom(s, t):
    body = (s/0.9)**2 + (t/0.7)**2 <= 1; disk = (s + 0.4)**2 + (t - 0.15)**2 <= 0.25**2; square = (s >= 0.2) & (s <= 0.55) & (t >= -0.4) & (t <= -0.05)
    return body*(1 + AMP*np.sin(1.2*np.pi*s)*np.cos(0.8*np.pi*t)) + 0.8*disk - 0.6*square
def rays(N, step):
    hp = 2/N; d = np.linspace(-np.sqrt(2), np.sqrt(2), ND); l = np.arange(-np.sqrt(2), np.sqrt(2) + step/2, step)
    for phi in np.deg2rad(ANG): s = d[:, None]*np.cos(phi) - l[None]*np.sin(phi); t = d[:, None]*np.sin(phi) + l[None]*np.cos(phi); yield (t + 1)/hp - 0.5, (s + 1)/hp - 0.5
def radon(img):
    N = img.shape[0]; step = 1/N; return np.concatenate([ndi.map_coordinates(img, [r, c], order=1, mode="constant", cval=0.0).sum(1)*step for r, c in rays(N, step)])
def matrix():
    """sparse matrix of the line integrals on the N1 x N1 grid (bilinear interpolation; contributions of pixels outside the grid are dropped)"""
    step = 1/N1; I, J, V = [], [], []
    for a, (r, c) in enumerate(rays(N1, step)):
        i0 = np.floor(r).astype(int); j0 = np.floor(c).astype(int); fr = r - i0; fc = c - j0; row = (a*ND + np.arange(ND))[:, None]*np.ones_like(i0)
        for di, dj, w in ((0, 0, (1 - fr)*(1 - fc)), (1, 0, fr*(1 - fc)), (0, 1, (1 - fr)*fc), (1, 1, fr*fc)):
            ii, jj = i0 + di, j0 + dj; ok = (ii >= 0) & (ii < N1) & (jj >= 0) & (jj < N1); I.append(row[ok]); J.append((ii*N1 + jj)[ok]); V.append(w[ok]*step)
    return sps.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(len(ANG)*ND, n))
cF = -1 + (np.arange(NF) + 0.5)*2/NF; c1 = -1 + (np.arange(N1) + 0.5)*2/N1; TRUTH = phantom(*np.meshgrid(c1, c1)).ravel(); F = matrix(); Ft = F.T.tocsr(); m = F.shape[0]
CLEAN = radon(phantom(*np.meshgrid(cF, cF))); SIG = REL*np.linalg.norm(CLEAN)/np.sqrt(m); err = lambda x: float(100*np.abs(x - TRUTH).sum()/np.abs(TRUTH).sum())
def data(seed): return CLEAN + SIG*np.random.default_rng(9 + seed).standard_normal(m)
# Jump prior (decision of Jan, 2026-12-20; test in test_twoD_boundary.py): L = [I (x) DI; DI (x) I] with the invertible N1 x N1 increment matrix DI of one dimension
# (first row e_1^T, then the forward differences): the first pixel of every row and column counts as an increment from zero, so that q = 2n, L has full column
# rank and the jump part is softly tied to zero on the two edges s = -1 and t = -1. Increment k of a block belongs to pixel k (the pixel minus its predecessor).
# The TGV keeps the (N1 - 1) x N1 forward difference matrix D1 (LF, qF).
D1 = sps.diags([-np.ones(N1 - 1), np.ones(N1 - 1)], [0, 1], shape=(N1 - 1, N1)); I1 = sps.identity(N1); LF = sps.vstack([sps.kron(I1, D1), sps.kron(D1, I1)]).tocsr(); qF = LF.shape[0]
DI = sps.diags([np.ones(N1), -np.ones(N1 - 1)], [0, -1], shape=(N1, N1)); L = sps.vstack([sps.kron(I1, DI), sps.kron(DI, I1)]).tocsr(); Lt = L.T.tocsr(); q = L.shape[0]
GRP = np.r_[np.arange(n), np.arange(n)]; KAP = np.bincount(GRP, minlength=n)   # pixel of every increment; increments per pixel (two)
def pcg(A, Mi, rhs, x0, tol, it_max=3000):
    """preconditioned conjugate gradient method; returns the solution and the number of iterations"""
    x = x0.copy(); r = rhs - A(x); z = Mi(r); p = z.copy(); rz = r @ z; nb = np.linalg.norm(rhs)
    for k in range(it_max):
        if np.linalg.norm(r) <= tol*nb: break
        Ap = A(p); a = rz/(p @ Ap); x += a*p; r -= a*Ap; z = Mi(r); rzn = r @ z; p = z + (rzn/rz)*p; rz = rzn
    return x, k

class Model:
    def __init__(self, y, smooth=True, ell=0.5, tol=1e-10, iso=False):
        bp = Ft @ y; a = (y @ (F @ bp))/np.sum((F @ bp)**2); self.c = float(np.std(a*bp)); self.y = y; self.iso = iso; rho = NE/q    # isotropic variant: same expected share rho of pixels with a jump
        self.vt = 0.5*self.c**2*(rho**2/(1 - rho**2) if iso else np.tan(np.pi*rho/2)**2); self.alpha = self.c**2; self.ell = ell; self.smooth = smooth
        G = np.exp(-0.5*((c1[:, None] - c1[None])/ell)**2); lam, V = np.linalg.eigh(G); keep = lam > tol*lam.max(); self.U = np.kron(V[:, keep], V[:, keep]); self.Lam = self.alpha*np.kron(lam[keep], lam[keep])
        self.B = F @ self.U; self.C = cho_factor(SIG**2*np.diag(1/self.Lam) + self.B.T @ self.B); z = np.random.default_rng(0).choice([-1.0, 1.0], size=(5, n)); self.cd = float(np.mean([zz @ self.Ad(zz) for zz in z])/n)
    def Sinv(self, v): return (v - self.B @ cho_solve(self.C, self.B.T @ v))/SIG**2 if self.smooth else v/SIG**2
    def Ad(self, v): return Ft @ self.Sinv(F @ v)
    def xs_of(self, r): return self.U @ (self.Lam*(self.B.T @ self.Sinv(r))) if self.smooth else np.zeros(n)
    def solve(self, th, rhs, x0, tol):
        """(F^T Sn^{-1} F + L^T D^{-1} L) x = rhs by CG, preconditioned with a sparse LU of L^T D^{-1} L + c I"""
        P = (Lt @ sps.diags(1/th) @ L).tocsc(); return pcg(lambda v: self.Ad(v) + P @ v, spl.splu(P + self.cd*sps.identity(n, format="csc")).solve, rhs, x0, tol)
    def mode(self, d):
        """conditional mode of the variances (one entry per difference) given the differences d"""
        return ((np.bincount(GRP, d**2, n)/2 + self.vt)/(BETA + 1 + KAP/2))[GRP] if self.iso else (d**2/2 + self.vt)/(BETA + 1.5)
    def elog(self, d):
        """E[log theta | d] per difference (Rao-Blackwellized; the posterior mean of theta itself is infinite for beta = 1/2)"""
        import scipy.special as ss
        return (np.log(self.vt + np.bincount(GRP, d**2, n)/2) - ss.digamma(BETA + KAP/2))[GRP] if self.iso else np.log(self.vt + 0.5*d**2) - ss.digamma(BETA + 0.5)
    def gamma_update(self, d, init=False, e1=1e-3):
        """variances of the gamma phase of the hybrid start: gamma hyperprior with eta = e1 and a scale such that a zero difference gets the same
        variance as under the inverse gamma hyperprior (compatibility condition); init: the initial variances (the scale)"""
        if not self.iso:
            vg = self.vt/((BETA + 1.5)*e1); return np.full(q, vg) if init else vg*(e1/2 + np.sqrt(e1**2/4 + d**2/(2*vg)))
        vg = self.vt/((BETA + 1 + KAP/2)*e1); s = np.bincount(GRP, d**2, n)
        return (vg if init else vg*(e1/2 + np.sqrt(e1**2/4 + s/(2*vg))))[GRP]
    def jump_cost(self, d, th):
        """-log of the conditional Gaussian density of the differences d plus -log of the inverse gamma hyperprior, up to constants"""
        if not self.iso: return float(np.sum(d**2/(2*th) + (BETA + 1.5)*np.log(th) + self.vt/th))
        tp = np.ones(n); tp[GRP] = th; on = KAP > 0
        return float(np.sum((np.bincount(GRP, d**2, n)/(2*tp) + (KAP/2 + BETA + 1)*np.log(tp) + self.vt/tp)[on]))
    def draw(self, d, rng):
        """draw of the variances (one entry per difference) given the differences d"""
        return ((self.vt + np.bincount(GRP, d**2, n)/2)/rng.gamma(BETA + KAP/2 + 1e-300))[GRP] if self.iso else (self.vt + 0.5*d**2)/rng.gamma(BETA + 0.5, size=q)
def ias2(M, **kw):
    """IAS from three starts: theta = 1, the hyperprior mode vartheta/(beta + 1) and the global hybrid (Remark 3.2); the result with the
    smallest objective; r["start"] lists all starts that tie with it (pwsmooth.start_label)"""
    R = [ias(M, th0=None, **kw), ias(M, th0=M.vt/(BETA + 1), **kw), ias(M, hybrid=True, **kw)]; r = min(R, key=lambda a: a["objective"])
    r["objectives"] = [a["objective"] for a in R]; r["start"] = pw.start_label(dict(zip(("ones", "mode", "hybrid"), r["objectives"]))); return r
def ias(M, it_max=300, tol=1e-5, th0=None, hybrid=False):
    """hybrid: gamma phase first (as in pwsmooth.ias), Model.gamma_update; th0 is then ignored"""
    th = np.ones(q) if th0 is None else np.full(q, th0); xj = np.zeros(n); rhs = Ft @ M.Sinv(M.y); cg = 0
    if hybrid:
        th = M.gamma_update(np.zeros(q), init=True)
        for _ in range(it_max):
            xj, k = M.solve(th, rhs, xj, 1e-8); cg += k; thn = M.gamma_update(L @ xj); ch = np.linalg.norm(thn - th)/np.linalg.norm(th); th = thn
            if ch < 5e-3: break
    for it in range(it_max):
        xj, k = M.solve(th, rhs, xj, 1e-8); cg += k; d = L @ xj; thn = M.mode(d); ch = np.linalg.norm(thn - th)/np.linalg.norm(th); th = thn
        if ch < tol: break
    xs = M.xs_of(M.y - F @ xj); res = F @ (xs + xj) - M.y
    G = res @ res/(2*SIG**2) + (0.5*np.sum((M.U.T @ xs)**2/M.Lam) if M.smooth else 0.0) + M.jump_cost(L @ xj, th)       # objective (3.2)
    return dict(x=xs + xj, xs=xs, xj=xj, theta=th, it=it + 1, cg=cg, converged=bool(ch < tol), objective=float(G))

NBR = [np.array([p + o if ok else n for o, ok, tied in ((-1, p % N1 > 0, True), (1, p % N1 < N1 - 1, False), (-N1, p >= N1, True), (N1, p < n - N1, False)) if ok or tied]) for p in range(n)];   # index n: the value zero beyond the two tied edges
Fc = F.tocsc(); ACOL = np.asarray(Fc.multiply(Fc).sum(0)).ravel()/SIG**2
def pixel_moves(M, xs, xj, rng, npix):
    """npix Metropolis-Hastings moves of single pixels of the jump part for the posterior with all variances integrated out (inverse gamma
    hyperprior, anisotropic prior): given the other pixels and the smooth part, the density of the value v of pixel p is
    exp(-|y - F x|^2/(2 sigma^2)) prod_k (vartheta + (v - v_k)^2/2)^(-beta - 1/2) over the neighbors k of p (with the value zero beyond the two tied edges). It has a mode near every neighbor value,
    so the pixel can change the side of an edge. Proposal: a neighbor value plus Cauchy noise with scale sqrt(2 vartheta) (independence proposal).
    The variances have to be drawn given the differences afterwards. Changes xj in place; returns the number of accepted moves and of accepted
    moves larger than 0.1."""
    r = M.y - F @ (xs + xj); xe = np.append(xj, 0.0); gam = np.sqrt(2*M.vt); e = BETA + 0.5; s2 = SIG**2; ptr, ind, dat = Fc.indptr, Fc.indices, Fc.data; acc = big = 0
    for p, kk, cq, lu in zip(rng.integers(n, size=npix), rng.random(npix), rng.standard_cauchy(npix), np.log(rng.random(npix))):
        nv = xe[NBR[p]]; v = xe[p]; idx = ind[ptr[p]:ptr[p + 1]]; val = dat[ptr[p]:ptr[p + 1]]; b = (val @ r[idx])/s2 + ACOL[p]*v; v1 = nv[int(kk*len(nv))] + gam*cq; d0 = v - nv; d1 = v1 - nv
        lt = -0.5*ACOL[p]*(v1*v1 - v*v) + b*(v1 - v) - e*np.log((M.vt + 0.5*d1*d1)/(M.vt + 0.5*d0*d0)).sum() + np.log((1/(gam*gam + d0*d0)).sum()/(1/(gam*gam + d1*d1)).sum())
        if lu < lt: xe[p] = v1; r[idx] -= val*(v1 - v); acc += 1; big += abs(v1 - v) > 0.1
    xj[:] = xe[:n]; return acc, big

class TGV:
    """second-order total generalized variation, min_{x,v} |F x - y|^2/(2 sigma^2) + lam |L x - v|_1 + ratio lam |E v|_1, with v on the grids
    of the differences, E v = (d_1 v_1, d_2 v_2, d_2 v_1 + d_1 v_2), and componentwise l1-norms (anisotropic, as the proposed prior).
    Solver: |s| is replaced by sqrt(s^2 + eps^2) and the problem is solved by iteratively reweighted least squares (lagged diffusivity)."""
    def __init__(self, y, eps):
        D62 = sps.diags([-np.ones(N1 - 2), np.ones(N1 - 2)], [0, 1], shape=(N1 - 2, N1 - 1)); I63 = sps.identity(N1 - 1); q1 = N1*(N1 - 1); Z = sps.csr_matrix
        K2 = sps.bmat([[Z((N1*(N1 - 2), n)), sps.kron(I1, D62), None], [Z((N1*(N1 - 2), n)), None, sps.kron(D62, I1)], [Z(((N1 - 1)**2, n)), sps.kron(D1, I63), sps.kron(I63, D1)]])
        q = qF; self.M = sps.vstack([sps.hstack([LF, -sps.identity(q)]), K2]).tocsr(); self.Mt = self.M.T.tocsr(); self.eps = eps; self.y = y; self.rhs = np.r_[Ft @ y, np.zeros(q)]/SIG**2
        self.reg = sps.diags(np.r_[np.full(n, F.multiply(F).sum()/(n*SIG**2)), np.zeros(q)]); self.z = np.zeros(n + q)
    def solve(self, lam, ratio=2.0, it_max=300, tol=1e-4):
        """returns the image; warm start from the last solution"""
        M, Mt = self.M, self.Mt; q = qF; w0 = np.r_[np.full(q, lam), np.full(M.shape[0] - q, ratio*lam)]; z = self.z; self.cg = 0
        for it in range(it_max):
            W = w0/np.sqrt((M @ z)**2 + self.eps**2); P = (Mt @ sps.diags(W) @ M).tocsc(); zn, k = pcg(lambda v: P @ v + np.r_[Ft @ (F @ v[:n]), np.zeros(q)]/SIG**2, spl.splu(P + self.reg).solve, self.rhs, z, 1e-7)
            ch = np.linalg.norm(zn[:n] - z[:n])/np.linalg.norm(zn[:n]); z = zn; self.cg += k
            if ch < tol: break
        self.z = z; self.it = it + 1; self.converged = bool(ch < tol); return z[:n].copy()

if __name__ == "__main__":
    pre, part = sys.argv[1], sys.argv[2]
    if part == "one":                                   # resumable: every finished step is stored
        seed = int(sys.argv[3]); f = f"{pre}_a{AMP:g}_s{seed}"; R = json.load(open(f + ".json")) if os.path.exists(f + ".json") else {}; y = data(seed); X = {}
        def save(): json.dump(R, open(f + ".json", "w"), indent=1)
        if "proposed" not in R:
            R.update(seed=seed, amp=AMP, sigma=float(SIG), truth_residual=float(np.sum((F @ TRUTH - y)**2)/(m*SIG**2)))
            for name, kw in (("proposed", {}), ("proposed_iso", dict(iso=True)), ("jumps", dict(smooth=False)), ("jumps_iso", dict(smooth=False, iso=True))):
                t0 = time.time(); M = Model(y, **kw); r = ias2(M); X[name] = r["x"]
                R[name] = dict(error=err(r["x"]), start=r["start"], it=r["it"], cg=r["cg"], converged=r["converged"], seconds=time.time() - t0, vartheta=float(M.vt), residual=float(np.sum((F @ r["x"] - y)**2)/(m*SIG**2)), jump_differences=int(np.sum(np.abs(L @ r["xj"]) > 0.25)))
                if name == "proposed": R.update(scale=M.c, rank=len(M.Lam)); X.update(xs=r["xs"], xj=r["xj"]); X["gp"] = M.xs_of(y); R["gp"] = dict(error=err(X["gp"]))
            if seed == 0: np.savez(f + ".npz", truth=TRUTH, y=y, **X)
            save()
        T = TGV(y, 1e-3*R["scale"]); G = R.setdefault("tgv_grid", {}); lams = 10**np.linspace(2, 0, 17)
        for lam in lams:                                    # decreasing parameters, warm starts
            if f"{lam:.6g}" not in G: x = T.solve(lam); G[f"{lam:.6g}"] = dict(error=err(x), residual=float(np.sum((F @ x - y)**2)/(m*SIG**2)), it=T.it, converged=T.converged); save()
        if "tgv_discrepancy" not in R:
            res = np.array([G[f"{l:.6g}"]["residual"] for l in lams]); k = int(np.argmax(res < 1)); assert 0 < k and res[k] < 1 <= res[k - 1]
            lam = float(np.exp(np.log(lams[k]) + (1 - res[k])/(res[k - 1] - res[k])*np.log(lams[k - 1]/lams[k]))); T.z[:] = 0; x = T.solve(lam)   # |F x - y|^2 = m sigma^2 by interpolation on the grid
            R["tgv_discrepancy"] = dict(error=err(x), lam=lam, residual=float(np.sum((F @ x - y)**2)/(m*SIG**2)), converged=T.converged)
            b = min(G, key=lambda l: G[l]["error"]); R["tgv_best"] = dict(error=G[b]["error"], lam=float(b), residual=G[b]["residual"])                # uses the truth: best parameter on the grid
            if seed == 0: T.z[:] = 0; xb = T.solve(float(b)); d = dict(np.load(f + ".npz")); np.savez(f + ".npz", tgv=x, tgv_best=xb, **d)
            save()
        print(f, {k: round(R[k]["error"], 2) for k in ("proposed", "proposed_iso", "jumps", "jumps_iso", "gp", "tgv_discrepancy", "tgv_best")}, flush=True)
    elif part == "gp":                                  # GP only with alpha and ell from the evidence (grid for ell, alpha by a search); adds "gp_eb" to the file of part one
        import scipy.optimize as so; seed = int(sys.argv[3]); f = f"{pre}_a{AMP:g}_s{seed}"; R = json.load(open(f + ".json")); y = data(seed); best = None
        for ell in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
            lam, V = np.linalg.eigh(np.exp(-0.5*((c1[:, None] - c1[None])/ell)**2)); keep = lam > 1e-10*lam.max(); U = np.kron(V[:, keep], V[:, keep]); sl = np.sqrt(np.kron(lam[keep], lam[keep])); B = (F @ U)*sl; E, Q = np.linalg.eigh(B.T @ B); E = np.maximum(E, 0); h = Q.T @ (B.T @ y)
            nle = lambda la: 0.5*(np.sum(np.log1p(np.exp(la)*E/SIG**2)) + (y @ y - np.sum(np.exp(la)*h**2/(SIG**2 + np.exp(la)*E)))/SIG**2); o = so.minimize_scalar(nle, bounds=(np.log(1e-4), np.log(1e4)), method="bounded")
            if best is None or o.fun < best[0]: al = float(np.exp(o.x)); best = (float(o.fun), ell, al, U @ (sl*(Q @ (al*h/(SIG**2 + al*E)))))
        R["gp_eb"] = dict(error=err(best[3]), ell=best[1], alpha=best[2]); json.dump(R, open(f + ".json", "w"), indent=1); print(f, R["gp_eb"], flush=True)
        if seed == 0: d = dict(np.load(f + ".npz")); d["gp_eb"] = best[3]; np.savez(f + ".npz", **d)
    elif part == "collect":                             # python run_ct.py SCRATCHPREFIX collect RESULTPREFIX
        import glob; res = sys.argv[3]; out = {}
        for f in sorted(glob.glob(pre + "_a*_s*.json")):
            R = json.load(open(f))
            if "tgv_best" in R and "gp_eb" in R: out.setdefault(f"{R['amp']:g}", []).append(R)
        S = {}
        for a, rows in out.items():
            S[a] = dict(realizations=len(rows), iso_better_than_aniso=int(sum(r["proposed_iso"]["error"] < r["proposed"]["error"] for r in rows)), proposed_better_than_tgv_best=int(sum(r["proposed"]["error"] < r["tgv_best"]["error"] for r in rows)), gp_eb_ell=[r["gp_eb"]["ell"] for r in rows], truth_residual=float(np.mean([r["truth_residual"] for r in rows])), proposed_better_than_jumps=int(sum(r["proposed"]["error"] < r["jumps"]["error"] for r in rows)), all_converged=bool(all(r[k]["converged"] for r in rows for k in ("proposed", "proposed_iso", "jumps", "jumps_iso", "tgv_discrepancy"))))
            for k in ("proposed", "proposed_iso", "jumps", "jumps_iso", "gp", "gp_eb", "tgv_discrepancy", "tgv_best"): v = np.array([r[k]["error"] for r in rows]); S[a][k] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
            print(a, {k: (round(v["mean"], 2) if isinstance(v, dict) else v) for k, v in S[a].items()})
        json.dump(dict(summary=S, rows=out), open(res + "_amp.json", "w"), indent=1)
    elif part == "chain":
        ch, nsw = int(sys.argv[3]), int(sys.argv[4]); tmax = float(sys.argv[5]) if len(sys.argv) > 5 else 1e9; f = f"{pre}_chain_{ch}.npz"; M = Model(data(0), iso=ISO); rng = np.random.default_rng([77, ch]); sq = np.sqrt(M.Lam); thin = 4
        if os.path.exists(f): d = np.load(f); it0 = int(d["it"]); th, xj, S = d["th"], d["xj"], list(d["S"]); sec = float(d["sec"]); rng.bit_generator.state = json.loads(str(d["rng"])); cgs = int(d["cg"]); mv = d["mv"]; lt, nlt = (d["lt"], int(d["nlt"])) if "lt" in d.files else (np.zeros(q), 0)
        else: it0, sec, cgs, S, mv = 0, 0.0, 0, [], np.zeros(3); lt, nlt = np.zeros(q), 0; assert not (MOVE and ISO); th = M.vt*np.exp(2*rng.standard_normal(q)) if ch % 2 else ias2(M)["theta"]; xj = np.zeros(n)    # even chains start at the MAP variances, odd ones at dispersed values
        t0 = time.time(); it = it0
        while it < nsw and time.time() - t0 < tmax:
            xs0 = M.U @ (sq*rng.standard_normal(len(sq))); yt = M.y - F @ xs0 - SIG*rng.standard_normal(m); xj, k = M.solve(th, Ft @ M.Sinv(yt) + Lt @ (rng.standard_normal(q)/np.sqrt(th)), xj, 1e-7); cgs += k
            xs = xs0 + M.xs_of(yt - F @ xj)
            if MOVE: a_, b_ = pixel_moves(M, xs, xj, rng, MOVE); mv += np.array([MOVE, a_, b_])
            d = L @ xj; th = M.draw(d, rng); it += 1
            if it > nsw//4: lt += M.elog(d); nlt += 1
            if it % thin == 0: S.append((xs + xj).astype(np.float32))
        np.savez(f, it=it, th=th, xj=xj, S=np.array(S), sec=sec + time.time() - t0, rng=json.dumps(rng.bit_generator.state), cg=cgs, mv=mv, lt=lt, nlt=nlt); print(f"chain {ch}: {it} of {nsw} sweeps, {sec + time.time() - t0:.0f} s, {cgs/max(it, 1):.0f} CG iterations per sweep", flush=True)
    elif part == "trace":                               # python run_ct.py SCRATCHPREFIX trace RESULTPREFIX: trace plots of the chains at three pixels
        import glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import run_sampling as rs
        res = sys.argv[3]; D = [np.load(f) for f in sorted(glob.glob(pre + "_chain_[0-9].npz"))]; nd = min(len(d["S"]) for d in D); X = np.array([d["S"][:nd] for d in D]); rx, ex = rs.rhat_ess(X[:, nd//4:]); R2 = rx.reshape(N1, N1); thin = 4
        # pixels (row i: t_2, column j: t_1): the center of the image, and the pixels with the largest R-hat in the left and in the right half
        iL = np.unravel_index(np.argmax(R2[:, :N1//2]), (N1, N1//2)); iR = np.unravel_index(np.argmax(R2[:, N1//2:]), (N1, N1//2)); P = [(N1//2, N1//2), (int(iL[0]), int(iL[1])), (int(iR[0]), int(iR[1]) + N1//2)]
        plt.rcParams.update({"font.size": 8, "mathtext.fontset": "cm", "font.family": "serif", "axes.linewidth": 0.5}); fig, ax = plt.subplots(3, 1, figsize=(6.6, 4.4), sharex=True, gridspec_kw=dict(hspace=0.32)); sw = thin*(1 + np.arange(nd)); out = dict(chains=len(D), stored=int(nd), thin=thin, pixels=[])
        for a, (i, j) in zip(ax, P):
            k = i*N1 + j
            for c, col in enumerate(("#0072B2", "#D55E00", "#009E73", "#CC79A7")[:len(D)]): a.plot(sw, X[c, :, k], lw=0.35, color=col, label=f"chain {c + 1}")
            a.axhline(TRUTH[k], color="0.25", lw=0.8, ls=(0, (3, 2)), label="truth"); a.axvspan(0, sw[nd//4 - 1], color="0.92", zorder=0); a.set_xlim(0, sw[-1]); a.tick_params(labelsize=7, length=2.5)
            a.set_title(rf"$(t_1, t_2) = ({c1[j]:.2f}, {c1[i]:.2f})$, $\widehat{{R}} = {rx[k]:.2f}$", fontsize=8, pad=3)
            out["pixels"].append(dict(row=i, column=j, t1=float(c1[j]), t2=float(c1[i]), rhat=float(rx[k]), ess=float(ex[k]), truth=float(TRUTH[k]), chain_means=[float(x) for x in X[:, nd//4:, k].astype(float).mean(1)], chain_sds=[float(x) for x in X[:, nd//4:, k].astype(float).std(1)]))
        ax[-1].set_xlabel("sweep"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.03), ncol=5, handlelength=1.6, columnspacing=1.4, handletextpad=0.5)
        fig.savefig(res + "_trace.pdf", bbox_inches="tight"); fig.savefig(res + "_trace.png", dpi=200, bbox_inches="tight"); json.dump(out, open(res + "_trace.json", "w"), indent=1)
        np.savez(res + "_trace.npz", sweeps=sw, traces=np.array([X[:, :, i*N1 + j] for i, j in P]), pixels=np.array(P)); print(out)
    elif part == "post":
        import glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import run_sampling as rs
        res = sys.argv[3]; D = [np.load(f) for f in sorted(glob.glob(pre + "_chain_[0-9].npz"))]; nd = min(len(d["S"]) for d in D); X = np.array([d["S"][nd//4:nd] for d in D]); rx, ex = rs.rhat_ess(X); A = X.reshape(-1, n).astype(float); mean = A.mean(0); lo, hi = np.quantile(A, [0.025, 0.975], axis=0); sd = A.std(0)
        Mp = np.load(sys.argv[4]); sw = [int(d["it"]) for d in D]; out = dict(chains=len(D), sweeps=sw, seconds=[float(d["sec"]) for d in D], cg_per_sweep=float(np.mean([int(d["cg"])/int(d["it"]) for d in D])), pixel_moves_per_sweep=MOVE, moves_proposed_accepted_larger_0p1=np.sum([d["mv"] for d in D], axis=0).tolist(), stored_per_chain=int(X.shape[1]), rhat_max=float(rx.max()), rhat_above_1p1=int((rx > 1.1).sum()), rhat_above_1p05=int((rx > 1.05).sum()),
            ess_min=float(ex.min()), ess_median=float(np.median(ex)), pixels_chain_means_differ_more_than_0p05=int((np.ptp(X.mean(1), axis=0) > 0.05).sum()), pixels_differ_more_than_0p2=int((np.ptp(X.mean(1), axis=0) > 0.2).sum()), pixels_frozen=int(((np.ptp(X.mean(1), axis=0) > 0.2) & (X.std(1).max(0) < 0.05)).sum()), chain_mean_errors=[err(x.astype(float).mean(0)) for x in X], amp=AMP, iso=ISO, mean_error=err(mean), map_error=err(Mp["proposed"]), coverage95=float(np.mean((lo <= TRUTH) & (TRUTH <= hi))), width95=float(np.mean(hi - lo))); TAU_EDGE = 0.25; G3 = X.reshape(-1, N1, N1); ph = (np.abs(np.diff(G3, axis=2)) > TAU_EDGE).mean(0); pv = (np.abs(np.diff(G3, axis=1)) > TAU_EDGE).mean(0); PE = np.zeros((N1, N1)); PE[:, :-1] = ph; PE[:-1, :] = np.maximum(PE[:-1, :], pv); PE = PE.ravel()
        out.update(sd_min=float(sd.min()), sd_median=float(np.median(sd)), sd_q99=float(np.quantile(sd, 0.99)), sd_max=float(sd.max()), edge_threshold=TAU_EDGE, edge_prob_above_0p5=int((PE > 0.5).sum()), edge_prob_between_0p05_and_0p95=int(((PE > 0.05) & (PE < 0.95)).sum()), rhat_mean=float(rx.mean()), rhat_median=float(np.median(rx)), rhat_q90=float(np.quantile(rx, 0.9)), rhat_q99=float(np.quantile(rx, 0.99))); json.dump(out, open(res + "_post.json", "w"), indent=1); print(out); np.savez(res + "_post.npz", mean=mean, sd=sd, edge=PE, truth=TRUTH, edge_threshold=TAU_EDGE)   # arrays of the figure (for fig_ct_post.py)
        plt.rcParams.update({"font.size": 8, "mathtext.fontset": "cm", "font.family": "serif"}); im = lambda v: v.reshape(N1, N1); vm = float(TRUTH.max()); ax_off = lambda a: (a.set_xticks([]), a.set_yticks([]))
        kw = dict(origin="lower", extent=(-1, 1, -1, 1), cmap="viridis", vmin=0, vmax=vm); sm = float(np.abs(Mp["xs"]).max())
        fig, ax = plt.subplots(2, 3, figsize=(5.9, 3.55), gridspec_kw=dict(wspace=0.45, hspace=0.16))
        for a, (v, ttl) in zip(ax.ravel(), ((Mp["proposed"], "proposed"), (Mp["xs"], "proposed: smooth part"), (Mp["xj"], "proposed: jump part"), (Mp["jumps"], "jump part only"), (Mp["gp_eb"], "GP only"), (Mp["tgv"], "TGV"))):
            h = a.imshow(im(v), **(dict(kw, cmap="RdBu_r", vmin=-sm, vmax=sm) if ttl.endswith("smooth part") else kw)); a.set_title(ttl, fontsize=8); ax_off(a)
            if ttl.endswith("smooth part"): hs, as_ = h, a
            else: hv = h
        fig.colorbar(hv, ax=ax.ravel().tolist(), fraction=0.03, pad=0.02).ax.tick_params(labelsize=6.5)
        cb = fig.colorbar(hs, cax=as_.inset_axes([1.04, 0, 0.07, 1])); cb.ax.tick_params(labelsize=6); cb.set_ticks([-0.4, 0, 0.4])
        fig.savefig(res + "_map.pdf", bbox_inches="tight"); fig.savefig(res + "_map.png", dpi=170, bbox_inches="tight")
        # posterior mean, pointwise posterior standard deviation (logarithmic color scale), and edge probability: the posterior probability that a pixel differs
        # by more than TAU_EDGE from its right or its upper neighbor (the larger of the two); chains pooled after the burn-in
        from matplotlib.colors import LogNorm; cand = [c*10.0**e for e in range(-6, 2) for c in (1, 2, 5)]; lo_ = max([c for c in cand if c <= sd.min()], default=float(sd.min())); tk = [c for c in cand if lo_ <= c <= sd.max()]
        fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.0), gridspec_kw=dict(wspace=0.32)); k0 = dict(origin="lower", extent=(-1, 1, -1, 1))
        for a, (v, ttl, k2) in zip(ax, ((mean, "posterior mean", kw), (sd, "posterior standard deviation", dict(k0, cmap="magma", norm=LogNorm(vmin=lo_, vmax=float(sd.max())))), (PE, "edge probability", dict(k0, cmap="gray_r", vmin=0, vmax=1)))):
            h = a.imshow(im(v), **k2); a.set_title(ttl, fontsize=8); ax_off(a); cb = plt.colorbar(h, ax=a, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6)
            if ttl.endswith("deviation"): cb.set_ticks(tk); cb.set_ticklabels([f"{c:g}" for c in tk]); cb.ax.minorticks_off()
        fig.savefig(res + "_post.pdf", bbox_inches="tight"); fig.savefig(res + "_post.png", dpi=170, bbox_inches="tight")
