"""Prints the tables and numbers of Section 7 of the paper from the summary files in a directory: either reference/ (the stored results of
the runs behind the paper) or the output directory of reproduce.sh. Nothing is computed here except averages and counts over the stored
rows; a block whose files are missing is skipped.
usage: python paper_numbers.py DIR"""
import sys, os, json

D = sys.argv[1] if len(sys.argv) > 1 else "reference"
MS = (128, 64, 32)


def load(name):
    f = os.path.join(D, name)
    return json.load(open(f)) if os.path.exists(f) else None


def block(title, files):
    """Loads the files of a block; prints the title, or which files are missing."""
    d = [load(f) for f in files]
    if any(x is None for x in d):
        print(f"\n-- {title}: skipped (missing: " + ", ".join(f for f, x in zip(files, d) if x is None) + ")")
        return None
    print(f"\n== {title}  [" + ", ".join(files) + "]")
    return d


def mean(v):
    return sum(v)/len(v)


# ---------------------------------------------------------------------------------------------- Table 1
C = block("Table 1: deblurring test, relative l1-errors in percent, mean of 10 noise realizations", [f"deblurring_compare_{m}.json" for m in MS])
if C:
    rows = (("proposed", "proposed"), ("GP only", "GP only (limiting case)"), ("hierarchical, 1st-order differences", "jumps only (limiting case)"),
            ("hierarchical, 2nd-order differences", "hierarchical, second differences (rule)"), ("variational problem", "smooth part + l1 (discrepancy principle)"),
            ("TV", "TV (discrepancy principle)"), ("TGV", "TGV (discrepancy principle)"), ("residual prior transform", "Xiao & Gelb (residual transform)"),
            ("  (update (2.8) of Xiao & Gelb as printed)", "Xiao & Gelb (update (2.8) as printed)"))
    print(f"{'method':44s}" + "".join(f"{'m = ' + str(m):>10s}" for m in MS))
    for name, key in rows:
        print(f"{name:44s}" + "".join(f"{c['summary'][key]['mean']:10.2f}" for c in C))
    st = [s for c in C for s in c["starts"]["proposed"]]
    print(f"initializations (proposed prior): at least two of the three reach the smallest objective in {sum('+' in s for s in st)} of {len(st)} data sets; "
          + ", ".join(f"{k} alone in {sum(s == k for s in st)}" for k in ("ones", "mode", "hybrid")))

S = block("random initializations of the BCD method", ["test_starts.json"])
if S:
    S = S[0]
    print(f"{2*S['NR']} random initializations per data set: smaller objective in {sum(r['improved'] for r in S['runs'])} of {len(S['runs'])} data sets")

T = block("Figure 1 (m = 32, first realization): relative l1-errors in percent", ["deblurring_teaser.json"])
if T:
    print(", ".join(f"{k} {v:.1f}" for k, v in T[0]["errors"].items()))

# ---------------------------------------------------------------------------------------------- Table 2
P = block("Table 2: samplers for the deblurring test, m = 32", ["deblurring_samplers.json"])
if P:
    sm = dict(P[0]["samplers"]); src = {k: "" for k in sm}
    H = load("deblurring_samplers_horst.json")
    if H:                                                                   # reference/: the rows of the model of Horst et al. are in a file of their own
        for k, v in H["samplers"].items():
            if k not in sm: sm[k] = v; src[k] = "  [deblurring_samplers_horst.json]"
    tm = load("deblurring_samplers_time_32.json")
    names = (("gibbs", "proposed prior, Gibbs (Algorithm 4.1)"), ("seq", "proposed prior, parts drawn in turn"),
             ("horst", "Horst et al., components drawn in turn"), ("horstjoint", "Horst et al., components drawn jointly"))
    print(f"{'sampler':42s}{'sweeps':>9s}{'max Rhat':>10s}{'sweeps/ESS largest':>20s}{'median':>9s}{'cost per sweep':>16s}")
    for k, name in names:
        if k not in sm: print(f"{name:42s}  (no chains found)"); continue
        s = sm[k]; cost = f"{tm['relative_to_gibbs'][k]:16.1f}" if tm else f"{'-':>16s}"
        print(f"{name:42s}{s['iterations']:9d}{s['rhat_x_max']:10.2f}{s['iterations_per_ess_x_max']:20.0f}{s['iterations_per_ess_x_median']:9.1f}{cost}{src[k]}")
    print(f"MAP estimate of this data set: error {P[0]['map_error']:.2f} %")

Q = block("Figure 5: posterior mean and 95 % credible intervals (m = 32, first realization)", ["deblurring_parts.json"])
if Q:
    for k, v in Q[0].items():
        print(f"{k.replace('gibbs', 'proposed prior,').replace('horstjoint', 'Horst et al.,'):32s} error of the mean {v['error']:6.2f} %, coverage {100*v['coverage']:5.1f} %")

# ---------------------------------------------------------------------------------------------- Table 3
O = block("Table 3: MAP estimate and posterior means, relative l1-errors in percent, mean of 10 noise realizations", [f"ours_paper_mean_{m}.json" for m in MS])
if O:
    print(f"{'estimate':44s}" + "".join(f"{'m = ' + str(m):>10s}" for m in MS))
    print(f"{'proposed, MAP estimate':44s}" + "".join(f"{o['map_error']['mean']:10.2f}" for o in O))
    print(f"{'proposed, posterior mean':44s}" + "".join(f"{o['mean_error']['mean']:10.2f}" for o in O))
    H = load("horst_summary.json")
    if H is None:
        print("model of Horst et al.: skipped (missing: horst_summary.json)")
    else:
        E = {(e["m"], e["seed"]): e["discard_0.5"]["mean_error"] for e in H["sets"] if (e["sampler"], e["test"]) == ("horstjoint", "paper")}
        print(f"{'model of Horst et al., posterior mean':44s}" + "".join(f"{mean([v for (m, s), v in E.items() if m == mm]):10.2f}" for mm in MS) + "   [horst_summary.json]")
        R = [r for o in O for r in o["rows"] if (r["m"], r["seed"]) in E]
        print(f"error of Horst et al. larger than that of our MAP estimate in {sum(E[r['m'], r['seed']] > r['map_error'] for r in R)} of {len(R)} data sets, "
              f"larger than that of our posterior mean in {sum(E[r['m'], r['seed']] > r['mean_error'] for r in R)} of {len(R)}")

# ---------------------------------------------------------------------------------------------- Section 7.2
A = block("Section 7.2: limited-angle CT, MAP estimates, relative l1-errors in percent, mean of 10 noise realizations", ["ct_amp.json"])
if A:
    S = A[0]["summary"]; keys = (("proposed", "proposed"), ("jumps", "jump part only"), ("gp_eb", "GP only"), ("tgv_discrepancy", "TGV"), ("tgv_best", "TGV, best parameter"))
    print(f"{'factor of the smooth variation':32s}" + "".join(f"{n:>22s}" for k, n in keys) + "   proposed better than jump part only / TGV (best)")
    for a in sorted(S, key=float):
        s = S[a]
        print(f"{a:32s}" + "".join(f"{s[k]['mean']:22.2f}" for k, n in keys) + f"   {s['proposed_better_than_jumps']} / {s['proposed_better_than_tgv_best']} of {s['realizations']}")

N = block("Section 7.2: sensitivity to N_E (mean error of the proposed prior in percent)", ["ct_sensitivity.json"])
if N:
    S = N[0]["summary"]
    print(", ".join(f"N_E = {ne}: {S[k]['proposed']:.2f}" for k, ne in (("NE100", 100), ("base", 300), ("NE1000", 1000)) if k in S))

G = block("Section 7.2: Gibbs sampler for the proposed prior (first realization)", ["pl_post.json"])
if G:
    g = G[0]
    print(f"{g['chains']} chains, sweeps {g['sweeps']}, CG iterations per sweep {g['cg_per_sweep']:.1f}")
    print(f"posterior mean: error {g['mean_error']:.2f} % (MAP estimate {g['map_error']:.2f} %), coverage of the 95 % intervals {100*g['coverage95']:.1f} %")
    print(f"Rhat: mean {g['rhat_mean']:.2f}, median {g['rhat_median']:.2f}, above 1.1 at {g['rhat_above_1p1']} pixels, largest {g['rhat_max']:.1f}; "
          f"chain means differ by more than 0.2 at {g['pixels_differ_more_than_0p2']} pixels")
    print("errors of the chain means: " + ", ".join(f"{v:.2f}" for v in sorted(g["chain_mean_errors"])) + " %")

G = block("Section 7.2: Gibbs sampler for the model of Horst et al. (first realization)", ["h_horst.json"])
if G:
    g = G[0]
    print(f"{g['chains']} chains, sweeps {g['sweeps']}, largest Rhat {g['rhat_max']:.4f}, error of the posterior mean {g['mean_error']:.1f} %")
