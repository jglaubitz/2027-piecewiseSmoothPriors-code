"""Model and Gibbs sampler of Horst, Afkham, Dong, and Lemvig, "Bayesian decomposition using Besov priors", Appl. Numer. Math. 229 (2026)
87-106 (their Section 3 and Algorithm 1), for the deblurring test of the paper (Section 7.1). Own implementation from the description there.
Model:   x = g + h on the n = 128 grid points; D g ~ N(0, Lambda) with periodic forward differences D (n x n), Lambda_ii ~ IG(1, 1e-5);
         h | lambda_h ~ N(0, (lambda_h W^T S^2 W)^{-1}): Besov prior with p = 2, DB(8) wavelets (PyWavelets, periodization, 7 levels), s_h = 3,
         S = diag(1, 2^(3 j) for the 2^j coefficients of level j = 0, ..., 6); lambda_h ~ Gamma(2, rate 1e-2).
         All values as in their Section 4.2 and Remark 2. The noise standard deviation is the true one.
SAMPLER: horst       their Algorithm 1:  g | h, Lambda;  h | g, lambda_h;  Lambda | g;  lambda_h | h
         horstjoint  the same model, but g and h are drawn jointly given the hyperparameters (g with h integrated out, then h | g), as in
                     Algorithm 4.1 of our paper
Deviations from their paper:
 (1) The two Gaussian conditionals are drawn exactly (Cholesky factorization; simultaneous diagonalization for h), whereas they solve the
     randomized least-squares problems (11a), (11b) with CGLS.
 (2) Lambda_ii | g ~ IG(alpha_1 + 1/2, beta_1 + (D g)_i^2/2), which follows from their posterior (10). Their (12) as printed has (D g)_i^2
     without the factor 1/2; the trailing argument "printed" uses that version.
 (3) The re-centering of their Remark 1 (mean of g moved to h) does not change x = g + h; it is applied only to the reported components.
The chains are stored in the format of run_sampling.py (X = g + h, LT = log Lambda, W = D g, LAM = lambda_h), so that
"run_sampling.py OUTPREFIX summary" covers them. A trailing argument "periodic" selects the periodic variant of the test.
Initial values: g = h = 0; hyperparameters drawn from the hyperpriors (default). Trailing argument "small": Lambda_ii = 1e-5 and
lambda_h = 10^U(-7, -5); "bulk": Lambda_ii = 1e-5 and lambda_h = 10^U(-3.5, -2.5). Observed for the deblurring test (2026-12-06): the bulk of
the posterior has lambda_h of the order 1e-3. From hyperprior draws (lambda_h of the order 100, g explains the whole signal) and from "small"
(h explains the whole signal), chains of both samplers stay for 10^4 to 10^5 sweeps in these states before they reach the bulk.
usage: python run_horst.py OUTPREFIX check
       python run_horst.py OUTPREFIX time [SECONDS] [M]     (time per sweep of gibbs, seq, mwg (run_sampling.py), horst, horstjoint, measured in turn; OUTPREFIX_time_M.json)
       python run_horst.py OUTPREFIX chain SAMPLER CHAIN NITER [TMAX] [M] [SEED] [NSTORE]   (OUTPREFIX_SAMPLER_CHAIN.npz; after TMAX seconds the state is
                                                            saved in OUTPREFIX_SAMPLER_CHAIN.state.npz and the same call continues the chain)
       python run_horst.py OUTDIR/ run TEST M SEED CHAIN SAMPLER [NITER]   (cluster: one chain of 10^6 sweeps; TEST = paper or periodic; OUTDIR/SAMPLER_TEST_M_SEED_CHAIN.npz)
       python run_horst.py OUTDIR/ runsum RESULT.json       (cluster: diagnostics of all data sets with four finished chains)
       python run_horst.py OUTPREFIX mean M SEED [NITER] [SAMPLER] [TMAX]   (posterior mean, 2 chains, default 60000 iterations with horstjoint;
                                                            OUTPREFIX_mean_M_SEED.json; after TMAX seconds (default 150) the same call continues)
       python run_horst.py OUTPREFIX mean M                 (merges the realizations found: OUTPREFIX_mean_M.json)"""
import sys, os, json, time, glob, warnings, numpy as np, pywt
from scipy.linalg.lapack import dpotrf, dpotrs, dtrtrs
from scipy.linalg.blas import dsyrk
warnings.filterwarnings("ignore", message="Level value")          # PyWavelets: 7 levels for n = 128 (full periodized transform, as in their paper)
import run_sampling as rs
N, SIG = rs.N, rs.SIG; A1, B1, A2, B2, SH, LEV = 1.0, 1e-5, 2.0, 1e-2, 3.0, 7; CODE = {"horst": 6, "horstjoint": 7}

class Model:
    def __init__(self, m=32, seed=0, periodic=False, printed=False):
        self.m, self.seed, self.periodic, self.printed = m, seed, periodic, printed; self.t, self.F, self.y, self.truth = rs.setup(m, seed, periodic=periodic)
        self.W = np.stack([np.concatenate(pywt.wavedec(e, "db8", mode="periodization", level=LEV)) for e in np.eye(N)], 1)              # wavelet coefficients = W @ h
        lev = np.concatenate([[0], np.repeat(np.arange(LEV), 2**np.arange(LEV))]); self.S = np.where(np.arange(N) == 0, 1.0, 2.0**(SH*lev))   # Besov scaling, their (6) with d = 1, p = 2
        self.D = np.roll(np.eye(N), 1, 1) - np.eye(N)                                                                                  # (D g)_i = g_{i+1} - g_i, periodic
        self.AtA = self.F.T @ self.F/SIG**2; self.Aty = self.F.T @ self.y/SIG**2; self.R = self.S[:, None]*self.W; self.P0 = self.R.T @ self.R  # prior precision of h = lambda_h P0
        Ri = self.W.T/self.S; Mm = Ri.T @ self.AtA @ Ri; gam, U = np.linalg.eigh(0.5*(Mm + Mm.T)); self.gam = np.maximum(gam, 0.0)
        self.T = Ri @ U; self.Ti = U.T @ self.R                                 # AtA = Ti^T diag(gam) Ti,  P0 = Ti^T Ti,  T = Ti^{-1}
        G = self.F @ Ri; kap, V = np.linalg.eigh(G @ G.T); self.kap = np.maximum(kap, 0.0); self.B = self.F.T @ V; self.Vty = V.T @ self.y   # F P0^{-1} F^T = V diag(kap) V^T
        self.i0 = np.arange(N); self.i1 = (self.i0 + 1) % N; self.dA = np.diag(self.AtA).copy(); self.oA = self.AtA[self.i0, self.i1].copy()
    def prec_g(self, Lam, Q=None):
        """Q + D^T diag(1/Lam) D (periodic tridiagonal); Q is overwritten"""
        q = 1.0/Lam; Q = np.zeros((N, N)) if Q is None else Q; Q[self.i0, self.i0] += q + np.roll(q, 1); Q[self.i0, self.i1] -= q; Q[self.i1, self.i0] -= q; return Q
    def _gauss(self, Q, b, rng):
        """draw from N(Q^{-1} b, Q^{-1}); Q is overwritten by its Cholesky factor"""
        c, info = dpotrf(Q, lower=1, overwrite_a=1); assert info == 0; x = dpotrs(c, b, lower=1)[0]; return x + dtrtrs(c, rng.standard_normal(N), lower=1, trans=1)[0]
    def draw_h(self, g, lam, rng):
        d = self.gam + lam; return self.T @ ((self.T.T @ (self.Aty - self.AtA @ g))/d + rng.standard_normal(N)/np.sqrt(d))
    def draw_g(self, h, Lam, rng): return self._gauss(self.prec_g(Lam, self.AtA.copy()), self.Aty - self.AtA @ h, rng)
    def draw_g_marginal(self, Lam, lam, rng):
        """g given the hyperparameters and the data with h integrated out: y = F g + noise with covariance sigma^2 I + F (lam P0)^{-1} F^T"""
        c = 1.0/(SIG**2 + self.kap/lam); return self._gauss(self.prec_g(Lam, dsyrk(1.0, self.B*np.sqrt(c), lower=1)), self.B @ (c*self.Vty), rng)   # only the lower triangle is used

def run_chain(M, name, ch, niter, tmax=1e9, nstore=100000, state=None, ckpt=20.0, init="prior", burn_frac=0.25):
    """state: file name. If the file exists, the chain is continued from it. The state is saved there every ckpt seconds and when the time limit is reached."""
    burn = int(niter*burn_frac); thin = max(1, -(-(niter - burn)//nstore)); ns = -(-(niter - burn)//thin); fac = 1.0 if M.printed else 0.5
    X = np.empty((ns, N), np.float32); LT = np.empty((ns, N), np.float32); Wd = np.empty((ns, N), np.float32); LAM = np.empty(ns); rng = np.random.default_rng([CODE[name], ch, M.m, M.seed, int(M.periodic), int(M.printed)])
    if state is not None and os.path.exists(state):
        st = np.load(state); it0, k, sec0 = int(st["it"]), int(st["k"]), float(st["seconds"]); g, h, Lam, lam, gs, hs = st["g"], st["h"], st["Lam"], float(st["lam"]), st["gs"], st["hs"]
        X[:k], LT[:k], Wd[:k], LAM[:k] = st["X"], st["LT"], st["W"], st["LAM"]; rng.bit_generator.state = json.loads(str(st["rng"])); assert int(st["niter"]) == niter and int(st["nstore"]) == nstore
    else:
        it0, k, sec0 = 0, 0, 0.0; gs = np.zeros(N); hs = np.zeros(N); g = np.zeros(N); h = np.zeros(N)
        if init == "prior": Lam = B1/rng.gamma(A1, size=N); lam = rng.gamma(A2)/B2          # initial hyperparameters: draws from the hyperpriors
        else: Lam = np.full(N, B1/A1); lam = 10.0**rng.uniform(*((-7, -5) if init == "small" else (-3.5, -2.5)))        # "small" / "bulk", see the docstring
    def save(nxt):
        np.savez(state + ".tmp.npz", it=nxt, k=k, seconds=sec0 + time.time() - t0, g=g, h=h, Lam=Lam, lam=lam, gs=gs, hs=hs, X=X[:k], LT=LT[:k], W=Wd[:k], LAM=LAM[:k], rng=json.dumps(rng.bit_generator.state), niter=niter, nstore=nstore); os.replace(state + ".tmp.npz", state)
    t0 = time.time(); tc = t0; it = it0 - 1
    for it in range(it0, niter):
        g = M.draw_g(h, Lam, rng) if name == "horst" else M.draw_g_marginal(Lam, lam, rng)
        h = M.draw_h(g, lam, rng); d = np.roll(g, -1) - g; Lam = (B1 + fac*d**2)/rng.gamma(A1 + 0.5, size=N); c = M.S*(M.W @ h); lam = rng.gamma(N/2 + A2)/(B2 + 0.5*(c @ c))
        if it >= burn and (it - burn) % thin == 0: X[k] = g + h; LT[k] = np.log(Lam); Wd[k] = d; LAM[k] = lam; gs += g - g.mean(); hs += h + g.mean(); k += 1
        if it % 256 == 0:
            now = time.time()
            if now - t0 > tmax: break
            if state is not None and now - tc > ckpt: save(it + 1); tc = time.time()
    sec = sec0 + time.time() - t0; done = it + 1 == niter
    if state is not None and not done: save(it + 1)
    info = dict(sampler=name, chain=ch, m=M.m, seed=M.seed, periodic=M.periodic, printed=M.printed, init=init, iterations=it + 1, planned=niter, burn=burn, thin=thin, seconds=sec, done=bool(done))
    return dict(X=X[:k], LT=LT[:k], W=Wd[:k], LAM=LAM[:k], G=gs/max(k, 1), H=hs/max(k, 1), info=info)

if __name__ == "__main__":
    pre, part = sys.argv[1], sys.argv[2]; per = "periodic" in sys.argv; prt = "printed" in sys.argv; ini = "small" if "small" in sys.argv else "bulk" if "bulk" in sys.argv else "prior"; a = [v for v in sys.argv[3:] if v not in ("periodic", "printed", "small", "bulk")]
    if part == "check":
        M = Model(32, 0); rng = np.random.default_rng(0); I = np.eye(N); Lam = B1/rng.gamma(A1, size=N); lam = 150.0; h = rng.standard_normal(N); g = rng.standard_normal(N)
        print("wavelet matrix orthogonal: |W W^T - I|_max = %.1e;  S: min %.0f, max %.0f;  D 1 = 0: %.1e" % (np.abs(M.W @ M.W.T - I).max(), M.S.min(), M.S.max(), np.abs(M.D @ np.ones(N)).max()))
        print("first rows of W reproduce pywt: %.1e" % np.abs(M.W @ h - np.concatenate(pywt.wavedec(h, "db8", mode="periodization", level=LEV))).max())
        Qh = M.AtA + lam*M.P0; print("simultaneous diagonalization: rel. error of (AtA + lam P0)^{-1} = %.1e" % (np.linalg.norm(M.T @ ((M.T.T)/(M.gam + lam)[:, None]) - np.linalg.inv(Qh))/np.linalg.norm(np.linalg.inv(Qh))))
        Pg = M.prec_g(Lam); print("precision of g: |P - D^T Lam^{-1} D|_max / |P|_max = %.1e" % (np.abs(Pg - M.D.T @ (M.D/Lam[:, None])).max()/np.abs(Pg).max()))
        Q = np.block([[M.AtA + Pg, M.AtA], [M.AtA, Qh]]); C = np.linalg.inv(Q); mu = C @ np.r_[M.Aty, M.Aty]; cc = 1.0/(SIG**2 + M.kap/lam); Qm = Pg + (M.B*cc) @ M.B.T
        print("g with h integrated out: rel. error of the covariance %.1e, of the mean %.1e" % (np.linalg.norm(np.linalg.inv(Qm) - C[:N, :N])/np.linalg.norm(C[:N, :N]), np.linalg.norm(np.linalg.solve(Qm, M.B @ (cc*M.Vty)) - mu[:N])/np.linalg.norm(mu[:N])))
        Gm = np.array([M.draw_g_marginal(Lam, lam, rng) for _ in range(20000)]); sdm = np.sqrt(np.diag(C[:N, :N])); print("draws of g | Lambda, lambda (20000): max |mean error| / sd = %.3f, max rel. error of the sd = %.3f" % (np.max(np.abs(Gm.mean(0) - mu[:N])/sdm), np.max(np.abs(Gm.std(0)/sdm - 1))))
        print("differences: |D g - (roll(g, -1) - g)|_max = %.1e;  |R h - S (W h)|_max = %.1e" % (np.abs(M.D @ g - (np.roll(g, -1) - g)).max(), np.abs(M.R @ h - M.S*(M.W @ h)).max()))
        G = np.array([M.draw_g(h, Lam, rng) for _ in range(20000)]); Cg = np.linalg.inv(M.AtA + Pg); mg = Cg @ (M.Aty - M.AtA @ h); sd = np.sqrt(np.diag(Cg))
        print("draws of g | h, Lambda (20000): max |mean error| / sd = %.3f (expected about %.3f), max rel. error of the sd = %.3f" % (np.max(np.abs(G.mean(0) - mg)/sd), 3/np.sqrt(20000), np.max(np.abs(G.std(0)/sd - 1))))
        H = np.array([M.draw_h(g, lam, rng) for _ in range(20000)]); Ch = np.linalg.inv(Qh); mh = Ch @ (M.Aty - M.AtA @ g); sd = np.sqrt(np.diag(Ch))
        print("draws of h | g, lambda (20000): max |mean error| / sd = %.3f, max rel. error of the sd = %.3f" % (np.max(np.abs(H.mean(0) - mh)/sd), np.max(np.abs(H.std(0)/sd - 1))))
    elif part == "time":
        # time per sweep of the five samplers (without storing draws): blocks of 100 sweeps of every sampler in turn, so that all samplers see the same state of the machine
        m = int(a[1]) if len(a) > 1 else 32; T = float(a[0]) if a else 60.0; M = Model(m, 0); p = rs.Problem(m, 0); rng = np.random.default_rng(1); VT, BETA, P = rs.VT, rs.BETA, p.P
        st = dict(th=VT*np.ones(P), w=np.zeros(P), th2=VT*np.ones(P), w2=np.zeros(P), th3=VT*np.ones(P), step=np.ones(P), g=np.zeros(N), h=np.zeros(N), Lam=np.full(N, 1e-3), lam=1e-3, g2=np.zeros(N), h2=np.zeros(N), Lam2=np.full(N, 1e-3), lam2=1e-3)
        def gibbs():
            xs, w = rs.gauss_joint(p, st["th"], rng); st["th"] = (VT + 0.5*w**2)/rng.gamma(BETA + 0.5, size=P)
        def seq():
            xs, st["w"] = rs.gauss_seq(p, st["th2"], st["w"], rng); st["th2"] = (VT + 0.5*st["w"]**2)/rng.gamma(BETA + 0.5, size=P)
        def mwg():
            xs, w = rs.gauss_joint(p, st["th3"], rng); psi = np.log(st["th3"]); b = VT + 0.5*w**2; prop = psi + st["step"]*rng.standard_normal(P)
            ok = np.log(rng.uniform(size=P)) < -(BETA + 0.5)*(prop - psi) - b*(np.exp(-prop) - np.exp(-psi)); st["th3"] = np.exp(np.where(ok, prop, psi))
        def hyper(g, h):
            d = np.roll(g, -1) - g; c = M.S*(M.W @ h); return (B1 + 0.5*d**2)/rng.gamma(A1 + 0.5, size=N), rng.gamma(N/2 + A2)/(B2 + 0.5*(c @ c))
        def horst():
            st["g"] = M.draw_g(st["h"], st["Lam"], rng); st["h"] = M.draw_h(st["g"], st["lam"], rng); st["Lam"], st["lam"] = hyper(st["g"], st["h"])
        def horstjoint():
            st["g2"] = M.draw_g_marginal(st["Lam2"], st["lam2"], rng); st["h2"] = M.draw_h(st["g2"], st["lam2"], rng); st["Lam2"], st["lam2"] = hyper(st["g2"], st["h2"])
        F = dict(gibbs=gibbs, seq=seq, mwg=mwg, horst=horst, horstjoint=horstjoint); tt = {k: 0.0 for k in F}; nn = {k: 0 for k in F}; t0 = time.perf_counter()
        while time.perf_counter() - t0 < T:
            for k, f in F.items():
                t1 = time.perf_counter()
                for _ in range(100): f()
                tt[k] += time.perf_counter() - t1; nn[k] += 100
        out = dict(m=m, seconds=T, sweeps=nn, ms_per_sweep={k: 1e3*tt[k]/nn[k] for k in F}, relative_to_gibbs={k: (tt[k]/nn[k])/(tt["gibbs"]/nn["gibbs"]) for k in F}); json.dump(out, open(f"{pre}_time_{m}.json", "w"), indent=1); print(out)
    elif part == "chain":
        name, ch, niter = a[0], int(a[1]), int(a[2]); tmax = float(a[3]) if len(a) > 3 else 1e9; m = int(a[4]) if len(a) > 4 else 32; seed = int(a[5]) if len(a) > 5 else 0; nstore = int(a[6]) if len(a) > 6 else 100000
        r = run_chain(Model(m, seed, per, prt), name, ch, niter, tmax, nstore, state=f"{pre}_{name}_{ch}.state.npz", init=ini); print(r["info"], flush=True)      # a chain that hit the time limit is continued by the same call
        if r["info"]["done"]: np.savez(f"{pre}_{name}_{ch}.npz", **{k: v for k, v in r.items() if k != "info"}, info=json.dumps(r["info"]))
    elif part == "run":
        # cluster run (hpc/PLAN_horst.md): one chain, stored from the first sweep (no burn-in here; runsum discards), 20000 stored draws.
        # Initial values by chain: 0, 1 hyperprior draws; 2 "small"; 3 "bulk". OUTPREFIX is a directory prefix; checkpoints every 5 minutes.
        a = sys.argv[3:]; test, m, seed, ch, smp = a[0], int(a[1]), int(a[2]), int(a[3]), a[4]; niter = int(a[5]) if len(a) > 5 else 1000000; f = f"{pre}{smp}_{test}_{m}_{seed}_{ch}"; assert test in ("paper", "periodic")
        if os.path.exists(f + ".npz"): print("done:", f); sys.exit()
        r = run_chain(Model(m, seed, test == "periodic", False), smp, ch, niter, 1e9, 20000, state=f + ".state.npz", ckpt=300.0, init=("prior", "prior", "small", "bulk")[ch], burn_frac=0.0)
        np.savez(f + ".npz", X=r["X"], LAM=r["LAM"].astype(np.float32), info=json.dumps(r["info"])); print(r["info"], flush=True)
    elif part == "runsum":
        # summary of the cluster run: for every data set and sampler with four finished chains, the first DISCARD of every chain is dropped
        out = dict(note="model of Horst et al.; chains 0, 1 start from hyperprior draws, 2 from small, 3 from bulk (see run_horst.py)", sets=[]); T = {}
        for f in sorted(glob.glob(pre + "horst*_*_*_*_[0-9].npz")):
            b = os.path.basename(f)[:-4].split("_")
            if ".state" not in f: T.setdefault((b[0], b[1], int(b[2]), int(b[3])), []).append(f)
        for (smp, test, m, seed), fs in sorted(T.items()):
            if len(fs) < 4: print("incomplete:", smp, test, m, seed, len(fs)); continue
            D = [np.load(f) for f in sorted(fs)]; inf = [json.loads(str(d["info"])) for d in D]; truth = rs.setup(m, seed, periodic=(test == "periodic"))[3]; X = np.array([d["X"] for d in D]); LAM = np.array([d["LAM"] for d in D], float); n = X.shape[1]
            e = dict(sampler=smp, test=test, m=m, seed=seed, sweeps=inf[0]["iterations"], seconds=[i["seconds"] for i in inf], init=[i["init"] for i in inf], log10_lambda_h_blocks=[[float(np.median(q)) for q in np.array_split(np.log10(l), 20)] for l in LAM])
            for disc in (0.25, 0.5):
                Y = X[:, int(disc*n):]; L = np.log(LAM[:, int(disc*n):])[:, :, None]; rx, ex = rs.rhat_ess(Y); rl, el = rs.rhat_ess(L); A = Y.reshape(-1, N).astype(float); mean = A.mean(0); lo, hi = np.quantile(A, [0.025, 0.975], axis=0)
                e[f"discard_{disc}"] = dict(mean_error=rs.err(mean, truth), sample_error=rs.sample_err(A, truth)[0], sample_error_sd=rs.sample_err(A, truth)[1], sample_error_chains=[rs.sample_err(y.astype(float), truth)[0] for y in Y], mean_error_chains=[rs.err(y.astype(float).mean(0), truth) for y in Y], rhat_x_max=float(rx.max()), rhat_x_above_1p1=int((rx > 1.1).sum()), ess_x_min=float(ex.min()), ess_x_median=float(np.median(ex)),
                                            coverage95=float(np.mean((lo <= truth) & (truth <= hi))), width95=float(np.mean(hi - lo)), rhat_lambda_h=float(rl[0]), ess_lambda_h=float(el[0]), lambda_h_median_chains=[float(np.median(l)) for l in LAM[:, int(disc*n):]])
            out["sets"].append(e); d5 = e["discard_0.5"]; print(f"{smp:10s} {test:8s} m {m:3d} seed {seed}: error {d5['mean_error']:.2f} (chains " + ", ".join(f"{v:.2f}" for v in d5["mean_error_chains"]) + f"), Rhat x {d5['rhat_x_max']:.3f}, lambda_h {d5['rhat_lambda_h']:.3f}, ESS min {d5['ess_x_min']:.0f}", flush=True)
        json.dump(out, open(sys.argv[3], "w"), indent=1)
        for smp in ("horstjoint", "horst"):
            for test in ("paper", "periodic"):
                for m in (128, 64, 32):
                    R = [e["discard_0.5"] for e in out["sets"] if (e["sampler"], e["test"], e["m"]) == (smp, test, m)]
                    if R: print(f"{smp} {test} m {m}: {len(R)} data sets, mean error {np.mean([r['mean_error'] for r in R]):.2f}, data sets with Rhat x > 1.1: {sum(r['rhat_x_max'] > 1.1 for r in R)}, coverage {np.mean([r['coverage95'] for r in R]):.3f}, width {np.mean([r['width95'] for r in R]):.3f}")
    elif part == "mean":
        m = int(a[0])
        if len(a) > 1:
            seed = int(a[1]); niter = int(a[2]) if len(a) > 2 else 60000; smp = a[3] if len(a) > 3 else "horstjoint"; tmax = float(a[4]) if len(a) > 4 else 150.0
            if os.path.exists(f"{pre}_mean_{m}_{seed}.json"): print(f"done: m {m}, realization {seed}"); sys.exit()
            M = Model(m, seed, per, prt); t0 = time.time(); R = []
            for ch in (0, 1):                                                # chains are kept in OUTPREFIX_mean_M_SEED_CHAIN.npz; a call that hits the time limit is continued by the same call
                f = f"{pre}_mean_{m}_{seed}_{ch}"
                if os.path.exists(f + ".npz"): d = np.load(f + ".npz"); R.append({k: d[k] for k in d.files if k != "info"} | dict(info=json.loads(str(d["info"])))); continue
                r = run_chain(M, smp, ch, niter, tmax - (time.time() - t0), 25000, state=f + ".state.npz", init=ini)
                if not r["info"]["done"]: print(f"incomplete: m {m}, realization {seed}, chain {ch}, {r['info']['iterations']} of {niter} iterations", flush=True); sys.exit()
                np.savez(f + ".npz", **{k: v for k, v in r.items() if k != "info"}, info=json.dumps(r["info"])); R.append(r)
            X = np.array([r["X"] for r in R]); rx, ex = rs.rhat_ess(X); rl, el = rs.rhat_ess(np.log(np.array([r["LAM"] for r in R]))[:, :, None]); A = X.reshape(-1, N).astype(float); mean = A.mean(0); lo, hi = np.quantile(A, [0.025, 0.975], axis=0)
            row = dict(m=m, seed=seed, sampler=smp, init=ini, iterations=niter, seconds=float(sum(r["info"]["seconds"] for r in R)), mean_error=rs.err(mean, M.truth), mean_error_chains=[rs.err(x.astype(float).mean(0), M.truth) for x in X], rhat_x_max=float(rx.max()), ess_x_min=float(ex.min()),
                       coverage95=float(np.mean((lo <= M.truth) & (M.truth <= hi))), width95=float(np.mean(hi - lo)), lambda_h_mean=float(np.mean([r["LAM"].mean() for r in R])), rhat_lambda_h=float(rl[0]), ess_lambda_h=float(el[0]))
            json.dump(row, open(f"{pre}_mean_{m}_{seed}.json", "w"), indent=1); np.save(f"{pre}_mean_{m}_{seed}.npy", np.c_[mean, lo, hi, np.mean([r["G"] for r in R], 0), np.mean([r["H"] for r in R], 0)]); print(row, flush=True)
        else:
            rows = [json.load(open(f)) for f in sorted(glob.glob(f"{pre}_mean_{m}_[0-9]*.json"), key=lambda f: int(f.split("_")[-1][:-5]))]; out = dict(m=m, realizations=len(rows), rows=rows)
            for k in ("mean_error", "coverage95", "width95", "rhat_x_max", "ess_x_min", "lambda_h_mean", "rhat_lambda_h"): v = np.array([r[k] for r in rows]); out[k] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
            json.dump(out, open(f"{pre}_mean_{m}.json", "w"), indent=1); print({k: v for k, v in out.items() if k != "rows"})
