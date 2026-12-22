"""Prior draws for Section 2 of the paper: smooth part x_s, jump part C w, and their sum x = x_s + C w for the gamma hyperprior with
small shape, theta ~ Gamma(h, 1), and the inverse gamma hyperprior, theta ~ IG(1/2, h^2/4). Grid, GP covariance (alpha = 0.5,
ell = 0.3, s0 = 1) and hyperpriors as in ps.py. Both rows use the same random numbers (theta = Q(zeta), w = sqrt(theta) xi, same zeta,
xi, x_s), so the smooth parts of the two rows coincide. All panels share one vertical axis.
The JSON file holds the numbers quoted in the text: quantiles of theta and the expected number of increments with |w| > 0.1, 0.5
(exact, with a Monte Carlo cross-check).
With the option wide, the figure has one row of four panels (jump part and sum for each hyperprior) and goes to OUTPREFIX_wide.
The environment variable PRIOR_IG="shape,scale" sets the inverse gamma hyperprior (overrides PRIOR_VT0).
The environment variable PRIOR_SEED sets the seed (default 103, selected for display with IG(1/2, 1e-4): for both hyperpriors, every draw has one to five increments above 0.3, none above 2.2, none above 0.3 among the first and last five, and a smooth part within +-2.2; seeds 50, 103, 215 of 0, ..., 299 qualify. The paper uses IG(1/2, h^2/4), for which these properties also hold).
The environment variable PRIOR_VT0 sets the inverse gamma hyperprior to IG(1/2, VT0 h^2) (default 0.25, the value of the paper).
The environment variable PRIOR_B sets the shape parameter B h of the gamma hyperprior (default 1, the value of the paper).
usage: python fig_prior.py OUTPREFIX [wide]   -> OUTPREFIX.pdf, OUTPREFIX.png, OUTPREFIX.json"""
import sys, os, json, numpy as np, scipy.special as sp, scipy.integrate as si, scipy.stats as st, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import ps
pre = sys.argv[1]; SEED, ND = int(os.environ.get("PRIOR_SEED", "103")), 3; rng = np.random.default_rng(SEED); n, t, h = ps.n, ps.t, ps.h
alpha, ell, s0 = 0.5, 0.3, 1.0; K = ps.gp_cov(alpha, ell, s0); Ls = np.linalg.cholesky(K + 1e-10*np.eye(n))
B = float(os.environ.get("PRIOR_B", "1")); BH = "h" if B == 1 else f"{B:g}h"   # shape parameter of the gamma hyperprior: B h
IG = [float(v) for v in os.environ.get("PRIOR_IG", "0.5,1e-4").split(",")]; e10 = np.log10(IG[1]); IGL = r"$\mathcal{IG}(%s, %s)$" % ("1/2" if IG[0] == 0.5 else f"{IG[0]:g}", "10^{%d}" % round(e10) if abs(e10 - round(e10)) < 1e-12 else f"{IG[1]:.2g}")   # inverse gamma hyperprior: shape, scale
VT0 = os.environ.get("PRIOR_VT0", "" if "PRIOR_IG" in os.environ else "0.25")   # inverse gamma hyperprior IG(1/2, VT0 h^2), the grid-consistent form (paper: VT0 = 1/4), unless PRIOR_IG is given
if VT0: IG = [0.5, float(VT0)*h**2]; IGL = r"$\mathcal{IG}(1/2, %s)$" % {"1": "h^2", "0.5": "h^2/2", "0.25": "h^2/4"}.get(VT0, VT0 + "h^2")
HP = {"gamma": ps.Gamma(B*h, 1.0), "inverse gamma": ps.InvGamma(*IG)}
xs = (Ls @ rng.standard_normal((n, ND))).T; zeta = rng.standard_normal((ND, n - 1)); xi = rng.standard_normal((ND, n - 1))

def p_exceed(hp, d):
    """P(|w| > d) for w | theta ~ N(0, theta), theta ~ hp: integral of erfc(d / sqrt(2 theta)) pi(theta) over theta (in u = log theta)."""
    if isinstance(hp, ps.InvGamma): return float(2*st.t(2*hp.beta, scale=np.sqrt(hp.vt/hp.beta)).sf(d))
    f = lambda u: sp.erfc(d/np.sqrt(2*np.exp(u)))*np.exp(hp.logpdf(np.exp(u)) + u)
    return float(si.quad(f, -60, 40, limit=2000, points=[-30, -10, -5, 0, 3])[0])

R = dict(n=n, h=h, seed=SEED, gp=dict(alpha=alpha, ell=ell, s0=s0), hyperpriors={}); D = {}
mc = np.random.default_rng(SEED + 1)
for name, hp in HP.items():
    th = hp.quantile(zeta); w = np.sqrt(th)*xi; D[name] = (th, w)
    thm = hp.quantile(mc.standard_normal((4000, n - 1))); wm = np.abs(np.sqrt(thm)*mc.standard_normal(thm.shape))
    R["hyperpriors"][name] = dict(repr=repr(hp),
        log10_theta_quantiles={f"{q:g}": float(hp.log_quantile(st.norm.ppf(q))/np.log(10)) for q in (0.01, 0.1, 0.5, 0.9, 0.99)},
        expected_number_exceeding={f"{d:g}": (n - 1)*p_exceed(hp, d) for d in (0.1, 0.5)},
        expected_number_exceeding_mc={f"{d:g}": float((wm > d).sum(1).mean()) for d in (0.1, 0.5)},
        prob_no_increment_exceeding={f"{d:g}": float((1 - p_exceed(hp, d))**(n - 1)) for d in (0.1, 0.5)},
        number_exceeding_in_draws={f"{d:g}": [int(v) for v in (np.abs(w) > d).sum(1)] for d in (0.1, 0.5)},
        max_abs_jump_part_in_draws=[float(v) for v in np.abs(np.cumsum(w, 1)).max(1)])
json.dump(R, open(pre + ".json", "w"), indent=1)

plt.rcParams.update({"font.size": 8, "mathtext.fontset": "cm", "font.family": "serif", "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
col = ["#0072B2", "#D55E00", "#009E73"]  # one color per draw; this trio stays distinguishable under color vision deficiencies
if len(sys.argv) > 2 and sys.argv[2] == "wide":   # one row: jump part and sum for each hyperprior
    fig, ax = plt.subplots(1, 4, figsize=(6.6, 1.7), sharey=True, gridspec_kw=dict(wspace=0.1))
    for r, (name, hl) in enumerate(zip(HP, (r"$\mathcal{G}(%s, 1)$" % BH, IGL))):
        for i in range(ND):
            xj = ps.C0 @ D[name][1][i]; ax[2*r].plot(t, xj, color=col[i], lw=1.35); ax[2*r + 1].plot(t, xs[i] + xj, color=col[i], lw=1.35)
        ax[2*r].set_title("jump part, " + hl, fontsize=7.5); ax[2*r + 1].set_title("sum, " + hl, fontsize=7.5)
    for a in ax: a.axhline(0, color="0.8", lw=0.4, zorder=0); a.set_xlim(t[0], t[-1]); a.tick_params(labelsize=7, length=2.5); a.set_xlabel("$t$"); a.set_xticks([-1, -0.5, 0, 0.5, 1]); a.set_xticklabels(["", "$-0.5$", "$0$", "$0.5$", ""])
    fig.savefig(pre + "_wide.pdf", bbox_inches="tight"); fig.savefig(pre + "_wide.png", dpi=200, bbox_inches="tight"); sys.exit()
fig, ax = plt.subplots(2, 3, figsize=(6.6, 3.3), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.14, wspace=0.18))
lab = {"gamma": "gamma", "inverse gamma": "inverse gamma"}   # the parameters are in the caption of the paper
for r, name in enumerate(HP):
    w = D[name][1]
    for i in range(ND):
        xj = ps.C0 @ w[i]
        for c, v in enumerate((xs[i], xj, xs[i] + xj)): ax[r, c].plot(t, v, color=col[i], lw=1.35)
    ax[r, 0].set_ylabel(lab[name], fontsize=8)
for a in ax.ravel(): a.axhline(0, color="0.8", lw=0.4, zorder=0); a.set_xlim(t[0], t[-1]); a.tick_params(labelsize=7, length=2.5)
for a in ax[1]: a.set_xlabel("$t$"); a.set_xticks([-1, -0.5, 0, 0.5, 1]); a.set_xticklabels(["$-1$", "$-0.5$", "$0$", "$0.5$", "$1$"])
for c, ttl in enumerate((r"smooth part $\mathbf{x}_{\mathrm{smooth}}$", r"jump part $\mathbf{x}_{\mathrm{jump}} = C\mathbf{w}$", r"sum $\mathbf{x} = \mathbf{x}_{\mathrm{smooth}} + C\mathbf{w}$")): ax[0, c].set_title(ttl, fontsize=8)
fig.canvas.draw()
for r in range(2):  # "+" and "=" in the gaps between the panels
    b = [ax[r, c].get_position() for c in range(3)]
    for c, sym in enumerate(("+", "=")): fig.text(0.5*(b[c].x1 + b[c + 1].x0), 0.5*(b[c].y0 + b[c].y1), sym, ha="center", va="center", fontsize=9)
fig.savefig(pre + ".pdf", bbox_inches="tight"); fig.savefig(pre + ".png", dpi=200, bbox_inches="tight"); print(json.dumps(R["hyperpriors"], indent=1))
