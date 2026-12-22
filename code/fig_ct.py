"""Figure of Section 7.2 (limited-angle CT test, a = 0.5, first noise realization): phantom, data, and the MAP estimates of the proposed prior,
the jump part alone, the GP prior alone, and TGV. The data and the estimates are read from the file of `run_ct.py one 0` / `gp 0`
(keys y, proposed, jumps, gp_eb, tgv; results/cluster_twod/ct_estimates.npz); nothing is computed here.
usage: python fig_ct.py ESTIMATES.npz OUTPREFIX   (writes OUTPREFIX.pdf and OUTPREFIX.png)"""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Mp = np.load(sys.argv[1]); out = sys.argv[2]; N1, NF, ND, AMP = 64, 512, 91, 0.5; ANG = np.arange(0, 120, 2.0)
def phantom(s, t):                                                    # as in run_ct.py
    body = (s/0.9)**2 + (t/0.7)**2 <= 1; disk = (s + 0.4)**2 + (t - 0.15)**2 <= 0.25**2; square = (s >= 0.2) & (s <= 0.55) & (t >= -0.4) & (t <= -0.05)
    return body*(1 + AMP*np.sin(1.2*np.pi*s)*np.cos(0.8*np.pi*t)) + 0.8*disk - 0.6*square
cF = -1 + (np.arange(NF) + 0.5)*2/NF; c1 = -1 + (np.arange(N1) + 0.5)*2/N1; img = phantom(*np.meshgrid(cF, cF)); assert np.allclose(Mp["truth"], phantom(*np.meshgrid(c1, c1)).ravel())
plt.rcParams.update({"font.size": 8, "mathtext.fontset": "cm", "font.family": "serif"}); vm = float(Mp["truth"].max()); kw = dict(origin="lower", extent=(-1, 1, -1, 1), cmap="viridis", vmin=0, vmax=vm)
fig, ax = plt.subplots(2, 3, figsize=(5.9, 3.55), gridspec_kw=dict(wspace=0.45, hspace=0.16))
P = (("phantom", img), ("data", None), ("proposed", Mp["proposed"]), ("jump part only", Mp["jumps"]), ("GP only", Mp["gp_eb"]), ("TGV", Mp["tgv"]))
for a, (ttl, v) in zip(ax.ravel(), P):
    a.set_title(ttl, fontsize=8); a.set_xticks([]); a.set_yticks([])
    if v is None:                                                     # data: y[a ND + d] for view angle a and detector position d
        hd = a.imshow(Mp["y"].reshape(len(ANG), ND).T, origin="lower", extent=(ANG[0] - 1, ANG[-1] + 1, -np.sqrt(2), np.sqrt(2)), aspect="auto", cmap="viridis"); a.set_xlim(0, 180); a.axvspan(119, 180, color="0.92", zorder=0)
        a.text(150, 0, "not\nmeasured", ha="center", va="center", fontsize=5.5, color="0.3"); a.set_xticks([0, 60, 120, 180]); a.set_xticklabels([r"$0^\circ$", r"$60^\circ$", r"$120^\circ$", r"$180^\circ$"]); a.tick_params(labelsize=6, length=2, pad=1.5); a.set_box_aspect(1)
        cb = fig.colorbar(hd, cax=a.inset_axes([1.04, 0, 0.07, 1])); cb.ax.tick_params(labelsize=6)
    else: hv = a.imshow(v if v.ndim == 2 else v.reshape(N1, N1), **kw)
fig.colorbar(hv, ax=ax.ravel().tolist(), fraction=0.03, pad=0.02).ax.tick_params(labelsize=6.5)
fig.savefig(out + ".pdf", bbox_inches="tight"); fig.savefig(out + ".png", dpi=170, bbox_inches="tight")
