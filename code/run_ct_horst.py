"""Model (ii) of Horst, Afkham, Dong, Lemvig ("Bayesian decomposition using Besov priors", arXiv:2506.18846v2; Appl. Numer. Math. 229 (2026)
87-106) for the limited-angle CT test of run_ct.py (amplitude a = 0.5, first noise realization), with their 2D settings:
f = g + h; periodic forward differences in both directions, D = [I (x) D1; D1 (x) I], D g | Lam ~ N(0, diag(Lam)), Lam_i ~ IG(1, 1e-5);
h with a Besov prior, p = 2, s_h = 3, orthonormal DB8 wavelets with periodization (6 levels on 64 x 64), pi(h | lam) ~ exp(-lam |S W h|^2/2),
S = 2^(s_h j) on the detail coefficients of level j = 0 (coarsest), ..., 5 and 1 on the scaling coefficient; lam ~ Gamma(2, rate 1e-2).
Their Gibbs sampler (Algorithm 1): g | h, Lam; h | g, lam; Lam | g; lam | h. The Gaussian conditionals are drawn exactly by perturbation-
optimization (they use randomize-then-optimize with CGLS): PCG to the relative tolerance 1e-8; g with the preconditioner of run_ct.py,
h in wavelet coordinates with a diagonal preconditioner. Lam | g ~ IG(1 + 1/2, 1e-5 + (D g)^2/2) (with the factor 1/2 of the Gaussian density,
see notes/findings.md). Initial values: chains 0, 1 draws from the hyperpriors; chain 2 lam in 10^(-7..-5), chain 3 lam in 10^(-3.5..-2.5)
("small" and "bulk" as for the 1D runs in run_horst.py), Lam = 1e-5, g = h = 0. Every 4th sweep of f = g + h is stored; lam every sweep.
usage: python run_ct_horst.py OUTPREFIX check
       python run_ct_horst.py OUTPREFIX chain CHAIN NSWEEP [TMAX]   (resumable; OUTPREFIX_horst_CHAIN.npz)
       python run_ct_horst.py OUTPREFIX post RESULTPREFIX [BURN]     (BURN: share of the sweeps discarded, default 0.25; RESULTPREFIX_horst.json, .pdf, .png)"""
import sys, os, json, time, numpy as np, scipy.sparse as sps, scipy.sparse.linalg as spl, pywt
import run_ct as c, run_sampling as rs
N1, n, F, Ft, SIG = c.N1, c.n, c.F, c.Ft, c.SIG; LEV, SH, A1, B1, A2, B2 = 6, 3.0, 1.0, 1e-5, 2.0, 1e-2
_, SL = pywt.coeffs_to_array(pywt.wavedec2(np.zeros((N1, N1)), "db8", mode="periodization", level=LEV))
def W(h): return pywt.coeffs_to_array(pywt.wavedec2(h.reshape(N1, N1), "db8", mode="periodization", level=LEV))[0].ravel()
def WT(cf): return pywt.waverec2(pywt.array_to_coeffs(cf.reshape(N1, N1), SL, output_format="wavedec2"), "db8", mode="periodization").ravel()
_lv = [np.ones((1, 1))] + [tuple(np.full(np.shape(SL[i][k]) if False else (2**(i - 1), 2**(i - 1)), 2.0**(SH*(i - 1))) for k in ("da", "ad", "dd")) for i in range(1, LEV + 1)]
S = pywt.coeffs_to_array(_lv)[0].ravel()
D1 = sps.diags([-np.ones(N1), np.ones(N1 - 1), [1.0]], [0, 1, -(N1 - 1)], shape=(N1, N1)); I1 = sps.identity(N1); D = sps.vstack([sps.kron(I1, D1), sps.kron(D1, I1)]).tocsr(); DT = D.T.tocsr()
class Model:
    def __init__(self):
        self.y = c.data(0); self.FtF_diag = np.asarray(F.multiply(F).sum(0)).ravel()/SIG**2; self.cd = float(self.FtF_diag.mean())
        cn = np.empty(n); E = np.eye(n)
        for j in range(n): cn[j] = np.sum((F @ WT(E[j]))**2)
        self.Bd = cn/SIG**2                                                     # diagonal of W F^T F W^T/sigma^2
    def draw_g(self, h, Lam, rng, x0):
        P = (DT @ sps.diags(1/Lam) @ D).tocsc(); rhs = Ft @ (self.y - F @ h + SIG*rng.standard_normal(F.shape[0]))/SIG**2 + DT @ (rng.standard_normal(D.shape[0])/np.sqrt(Lam))
        return c.pcg(lambda v: Ft @ (F @ v)/SIG**2 + P @ v, spl.splu(P + self.cd*sps.identity(n, format="csc")).solve, rhs, x0, 1e-8)
    def draw_c(self, g, lam, rng, c0):
        d = lam*S**2; rhs = W(Ft @ (self.y - F @ g + SIG*rng.standard_normal(F.shape[0])))/SIG**2 + np.sqrt(lam)*S*rng.standard_normal(n); pre = 1/(self.Bd + d)
        return c.pcg(lambda v: W(Ft @ (F @ WT(v)))/SIG**2 + d*v, lambda r: pre*r, rhs, c0, 1e-8)

if __name__ == "__main__":
    pre, part = sys.argv[1], sys.argv[2]
    if part == "check":
        rng = np.random.default_rng(0); x = rng.standard_normal(n); cf = W(x); print("orthonormal wavelets: |W^T W x - x| =", np.abs(WT(cf) - x).max(), " |W x| - |x| =", np.linalg.norm(cf) - np.linalg.norm(x))
        print("levels of S:", sorted(set(S.tolist())), " periodic differences of a constant:", np.abs(D @ np.ones(n)).max())
    elif part == "chain":
        ch, nsw = int(sys.argv[3]), int(sys.argv[4]); tmax = float(sys.argv[5]) if len(sys.argv) > 5 else 1e9; f = f"{pre}_horst_{ch}.npz"; t0 = time.time(); M = Model(); thin = 4
        if os.path.exists(f):
            d = np.load(f); it, sec, cgs = int(d["it"]), float(d["sec"]), d["cg"]; g, cf, Lam, lam = d["g"], d["cf"], d["Lam"], float(d["lam"]); X, LAM = list(d["X"]), list(d["LAM"])
            rng = np.random.default_rng(); rng.bit_generator.state = json.loads(str(d["rng"]))
        else:
            rng = np.random.default_rng([79, ch]); it, sec, cgs, X, LAM = 0, 0.0, np.zeros(2), [], []; g = np.zeros(n); cf = np.zeros(n)
            if ch < 2: Lam = B1/rng.gamma(A1, size=D.shape[0]); lam = rng.gamma(A2)/B2
            else: Lam = np.full(D.shape[0], B1/A1); lam = 10.0**rng.uniform(*((-7, -5) if ch == 2 else (-3.5, -2.5)))
        t1 = time.time() - t0
        while it < nsw and time.time() - t0 < tmax:
            g, k1 = M.draw_g(WT(cf), Lam, rng, g); cf, k2 = M.draw_c(g, lam, rng, cf); cgs += [k1, k2]
            dg = D @ g; Lam = (B1 + 0.5*dg**2)/rng.gamma(A1 + 0.5, size=D.shape[0]); lam = rng.gamma(n/2 + A2)/(B2 + 0.5*np.sum((S*cf)**2)); it += 1; LAM.append(lam)
            if it % thin == 0: X.append((g + WT(cf)).astype(np.float32))
        sec += time.time() - t0 - t1
        np.savez(f, it=it, sec=sec, cg=cgs, g=g, cf=cf, Lam=Lam, lam=lam, X=np.array(X), LAM=np.array(LAM), rng=json.dumps(rng.bit_generator.state))
        print(f"horst chain {ch}: {it} of {nsw} sweeps, {sec:.0f} s (setup {t1:.0f} s), CG iterations per sweep {cgs[0]/max(it, 1):.0f} (g), {cgs[1]/max(it, 1):.0f} (h), lambda {lam:.3g}, error of the last draw {c.err(X[-1]) if X else float('nan'):.2f}", flush=True)
    elif part == "post":
        import glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        res = sys.argv[3]; bf = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25; Dd = [np.load(q) for q in sorted(glob.glob(pre + "_horst_[0-9].npz"))]; nd = min(len(d["X"]) for d in Dd); X = np.array([d["X"][int(bf*nd):nd] for d in Dd]).astype(float)
        nl = min(len(d["LAM"]) for d in Dd); LA = np.array([np.log10(d["LAM"][int(bf*nl):nl]) for d in Dd]); rx, ex = rs.rhat_ess(X); rl, el = rs.rhat_ess(LA[:, :, None]); A = X.reshape(-1, n); mean = A.mean(0); lo, hi = np.quantile(A, [0.025, 0.975], axis=0)
        out = dict(chains=len(Dd), sweeps=[int(d["it"]) for d in Dd], seconds_per_sweep=float(np.mean([float(d["sec"])/int(d["it"]) for d in Dd])), cg_per_sweep=(np.sum([d["cg"] for d in Dd], 0)/sum(int(d["it"]) for d in Dd)).tolist(), burn=bf, used_per_chain=int(X.shape[1]),
                   rhat_max=float(rx.max()), rhat_above_1p1=int((rx > 1.1).sum()), ess_min=float(ex.min()), ess_median=float(np.median(ex)), rhat_lambda=float(rl[0]), ess_lambda=float(el[0]), lambda_chain_medians=[float(10**np.median(l)) for l in LA],
                   mean_error=c.err(mean), chain_mean_errors=[c.err(x.mean(0)) for x in X], coverage95=float(np.mean((lo <= c.TRUTH) & (c.TRUTH <= hi))), width95=float(np.mean(hi - lo)))
        # pointwise standard deviation and edge probability as in run_ct.py post (probability that a pixel differs by more than TAU_EDGE from its right or upper neighbor)
        TAU_EDGE = 0.25; sd = A.std(0); G3 = X.reshape(-1, N1, N1); PE = np.zeros((N1, N1)); PE[:, :-1] = np.mean([(np.abs(np.diff(g, axis=1)) > TAU_EDGE) for g in G3], axis=0); PE[:-1, :] = np.maximum(PE[:-1, :], np.mean([(np.abs(np.diff(g, axis=0)) > TAU_EDGE) for g in G3], axis=0)); PE = PE.ravel()
        out.update(sd_min=float(sd.min()), sd_median=float(np.median(sd)), sd_q99=float(np.quantile(sd, 0.99)), sd_max=float(sd.max()), edge_threshold=TAU_EDGE, edge_prob_above_0p5=int((PE > 0.5).sum()), edge_prob_between_0p05_and_0p95=int(((PE > 0.05) & (PE < 0.95)).sum()))
        json.dump(out, open(res + "_horst.json", "w"), indent=1); print(out); np.savez(res + "_horst.npz", mean=mean, sd=sd, edge=PE, truth=c.TRUTH, edge_threshold=TAU_EDGE)   # arrays for fig_ct_post.py
        plt.rcParams.update({"font.size": 8, "mathtext.fontset": "cm", "font.family": "serif"}); fig, ax = plt.subplots(1, 3, figsize=(6.6, 1.95), gridspec_kw=dict(wspace=0.4))
        for a, (v, ttl, kw) in zip(ax, ((mean, "posterior mean", dict(cmap="viridis", vmin=0, vmax=float(c.TRUTH.max()))), (A.std(0), "standard deviation", dict(cmap="magma", vmin=0)))):
            h_ = a.imshow(v.reshape(N1, N1), origin="lower", extent=(-1, 1, -1, 1), **kw); a.set_title(ttl, fontsize=8); a.set_xticks([]); a.set_yticks([]); plt.colorbar(h_, ax=a, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)
        for l in LA: ax[2].plot(l, lw=0.5)
        ax[2].set_title(r"$\log_{10} \lambda_h$ (after burn-in)", fontsize=8); ax[2].tick_params(labelsize=6)
        fig.savefig(res + "_horst.pdf", bbox_inches="tight"); fig.savefig(res + "_horst.png", dpi=170, bbox_inches="tight")
