"""Figure of Section 7.1: posterior mean and pointwise 95 % credible intervals of the signal, the smooth part, and the jump part for the
deblurring test with m = 32 (first realization). Top row: proposed prior (chains of `run_sampling.py chain gibbs`); bottom row: model of Horst
et al. (chains of `run_horst.py chain horstjoint`). The chains are those of Table 2 and are read from CHAINPREFIX_{gibbs,horstjoint}_[0-3].npz.
Convention for both models and for the truth: the mean of the jump part over the grid is subtracted from the jump part of every draw and added
to the smooth part (a constant can be moved between the two parts; re-centering of Horst et al., see run_horst.py). For the model of Horst et
al., the jump part g is recovered from the stored periodic differences d_i = g_{i+1} - g_i.
Also writes the relative l1-error of the posterior mean (percent), the coverage and the mean width of the intervals for the six panels.
usage: python fig_posterior_parts.py CHAINPREFIX OUTPREFIX   (writes OUTPREFIX.pdf, OUTPREFIX.png, OUTPREFIX.json)"""
import sys, json, glob, numpy as np, run_sampling as rs
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pre, out = sys.argv[1], sys.argv[2]; p = rs.Problem(32, 0); t = p.t; N = rs.N
def parts(name):
    X, J = [], []
    for f in sorted(glob.glob(f"{pre}_{name}_[0-9].npz")):
        d = np.load(f); x = d["X"].astype(np.float32); w = d["W"].astype(np.float32)
        j = w @ p.C.T.astype(np.float32) if name == "gibbs" else np.concatenate([np.zeros((len(w), 1), np.float32), np.cumsum(w[:, :-1], 1)], 1)   # ours: C w; Horst: g - g_1 from d_i = g_{i+1} - g_i
        j = j - j.mean(1, keepdims=True); X.append(x); J.append(j)
    X = np.concatenate(X); J = np.concatenate(J); return X, X - J, J
def summ(A): A = A.astype(np.float64); lo, hi = np.quantile(A, [0.025, 0.975], axis=0); return A.mean(0), lo, hi
tf = np.linspace(-1, 1, 4065); jm = rs.JP(t).mean(); TR = (lambda q: rs.SM(q) + rs.JP(q), lambda q: rs.SM(q) + jm, lambda q: rs.JP(q) - jm); TRg = [f(t) for f in TR]
plt.rcParams.update({"font.size": 8, "mathtext.fontset": "cm", "font.family": "serif", "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
fig, ax = plt.subplots(2, 3, figsize=(6.6, 3.9), sharex=True, sharey="col", gridspec_kw=dict(wspace=0.22, hspace=0.12)); R = {}
for r, (name, lab) in enumerate((("gibbs", "proposed prior"), ("horstjoint", "model of Horst et al."))):
    P = parts(name)
    for c, (A, ttl) in enumerate(zip(P, ("signal", "smooth part", "jump part"))):
        mean, lo, hi = summ(A); a = ax[r, c]; a.fill_between(t, lo, hi, color="#0072B2", alpha=0.25, lw=0, label="95% interval"); a.plot(tf, TR[c](tf), color="0.45", lw=0.9, label="truth"); a.plot(t, mean, color="#0072B2", lw=1.0, label="posterior mean")
        a.set_xlim(-1, 1); a.set_xticks([-1, -0.5, 0, 0.5, 1]); a.tick_params(labelsize=7, length=2.5)
        if r == 0: a.set_title(ttl, fontsize=8)
        else: a.set_xlabel("$t$")
        R[f"{name} {ttl}"] = dict(error=float(100*np.abs(mean - TRg[c]).sum()/np.abs(TRg[c]).sum()), coverage=float(np.mean((lo <= TRg[c]) & (TRg[c] <= hi))), width=float(np.mean(hi - lo)))
    ax[r, 0].set_ylabel(lab, fontsize=8); del P
fig.legend(*ax[0, 0].get_legend_handles_labels(), frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, handlelength=1.6, columnspacing=1.6, handletextpad=0.5)
fig.savefig(out + ".pdf", bbox_inches="tight"); fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); json.dump(R, open(out + ".json", "w"), indent=1)
for k, v in R.items(): print(f"{k:28s} error {v['error']:6.2f} %   coverage {100*v['coverage']:5.1f} %   mean width {v['width']:.3f}")
