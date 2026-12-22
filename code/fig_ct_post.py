"""Figure of Section 7.2: posterior mean, pointwise posterior standard deviation (logarithmic color scale, common to both rows), and edge
probability for the limited-angle CT test, first noise realization. The edge probability of a pixel is the larger of the two posterior
probabilities that it differs by more than the threshold from its right and from its upper neighbor (this is what the two `post` parts
compute; it is not the probability that it differs from at least one of the two). Top row: proposed prior (arrays of `run_ct.py post`,
RESULTPREFIX_post.npz); bottom row: model of Horst et al. (arrays of `run_ct_horst.py post`, RESULTPREFIX_horst.npz). Nothing is sampled
here. OUTPREFIX.json holds counts read off the arrays: the pixels at which the true image differs by more than the threshold from its right
or upper neighbor ("true edge pixels"), and for both models how the pixels with an edge probability above 0.5 split into true edge pixels
and other pixels.
usage: python fig_ct_post.py OURS_post.npz HORST_horst.npz OUTPREFIX   (writes OUTPREFIX.pdf, OUTPREFIX.png, and OUTPREFIX.json)"""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
A, B, out = np.load(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3]; N1 = 64; assert np.allclose(A["truth"], B["truth"]) and float(A["edge_threshold"]) == float(B["edge_threshold"])
# summary (OUTPREFIX.json): true edge pixels by the rule of the two `post` parts, and the split of the pixels with an edge probability above 0.5
tau = float(A["edge_threshold"]); T2 = A["truth"].reshape(N1, N1); ET = np.zeros((N1, N1), bool); ET[:, :-1] = np.abs(np.diff(T2, axis=1)) > tau; ET[:-1, :] |= np.abs(np.diff(T2, axis=0)) > tau; ET = ET.ravel()
S = dict(edge_threshold=tau, true_edge_pixels=int(ET.sum()), truth_max=float(A["truth"].max()))
for nm, Z in (("proposed", A), ("horst", B)):
    hi = Z["edge"] > 0.5; S[nm] = dict(sd_median=float(np.median(Z["sd"])), edge_prob_above_0p5=int(hi.sum()), of_these_true_edge_pixels=int((hi & ET).sum()), of_these_other_pixels=int((hi & ~ET).sum()), true_edge_pixels_at_most_0p5=int((~hi & ET).sum()), edge_prob_below_0p05=int((Z["edge"] < 0.05).sum()), edge_prob_above_0p95=int((Z["edge"] > 0.95).sum()),
                           mean_min=float(Z["mean"].min()), mean_max=float(Z["mean"].max()), mean_below_minus_0p1=int((Z["mean"] < -0.1).sum()))
S["sd_median_ratio_horst_to_proposed"] = S["horst"]["sd_median"]/S["proposed"]["sd_median"]; json.dump(S, open(out + ".json", "w"), indent=1); print(S)
plt.rcParams.update({"font.size": 8, "mathtext.fontset": "cm", "font.family": "serif"}); k0 = dict(origin="lower", extent=(-1, 1, -1, 1)); vm = float(A["truth"].max())
smin = min(float(A["sd"].min()), float(B["sd"].min())); smax = max(float(A["sd"].max()), float(B["sd"].max())); cand = [c*10.0**e for e in range(-6, 2) for c in (1, 2, 5)]; lo = max([c for c in cand if c <= smin], default=smin); tk = [c for c in cand if lo <= c <= smax]
fig, ax = plt.subplots(2, 3, figsize=(6.6, 4.0), gridspec_kw=dict(wspace=0.32, hspace=0.1))
for r, (Z, lab) in enumerate(((A, "proposed prior"), (B, "model of Horst et al."))):
    for a, (key, ttl, kw) in zip(ax[r], (("mean", "posterior mean", dict(cmap="viridis", vmin=0, vmax=vm)), ("sd", "posterior standard deviation", dict(cmap="magma", norm=LogNorm(vmin=lo, vmax=smax))), ("edge", "edge probability", dict(cmap="gray_r", vmin=0, vmax=1)))):
        h = a.imshow(Z[key].reshape(N1, N1), **k0, **kw); a.set_xticks([]); a.set_yticks([]); cb = plt.colorbar(h, ax=a, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6.5)
        if key == "sd": cb.set_ticks(tk); cb.set_ticklabels([f"{c:g}" for c in tk]); cb.ax.minorticks_off()
        if r == 0: a.set_title(ttl, fontsize=8)
    ax[r, 0].set_ylabel(lab, fontsize=8)
fig.savefig(out + ".pdf", bbox_inches="tight"); fig.savefig(out + ".png", dpi=170, bbox_inches="tight")
