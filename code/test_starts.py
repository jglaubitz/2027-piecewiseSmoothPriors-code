"""Do more initializations of the BCD method find better stationary points? (Remark 3.1 of the paper; deblurring test of Section 7.1.)
For every data set (m observations, noise realization SEED) the data are centered (level c_hat = argmin_c |y - c F 1|_2 subtracted, see test_level.py)
and the first stage of the two-stage method (kernel fixed at its initial values, so that the objective (3.2) is comparable) is run from
    the three initializations of the paper: theta = 1, the mode of the hyperprior, the hybrid scheme;
    NR random initializations of type "lognormal": theta_k = vartheta exp(2 xi_k), xi_k ~ N(0, 1);
    NR random initializations of type "prior":     theta_k drawn from the hyperprior IG(1/2, vartheta).
Every result is continued with the second stage (kernel parameters updated). Reported per data set: the smallest first-stage objective among the
three and among all initializations, and the errors of the estimates selected by them; also the smallest error among all (uses the truth).
Error: 100 |x - truth|_1 / |truth|_1 (uncentered truth).
usage: python test_starts.py OUT.json [NR] [NPROC]"""
import sys, json, numpy as np
from multiprocessing import Pool
import pwsmooth as pw, run_sampling as rs
NR = int(sys.argv[2]) if len(sys.argv) > 2 else 10

def task(a):
    m, seed = a; t, F, y0, truth = rs.setup(m, seed); one = F @ np.ones(len(t)); ch = float(one @ y0/(one @ one)); y = y0 - ch*one; tr = truth - ch
    vt = pw.rule_data(y, len(t)); s0 = float(np.std(y)); a0 = float(np.var(y)); l0 = float(t[-1] - t[0])/4; rng = np.random.default_rng([77, m, seed]); P = len(t) - 1
    starts = [("ones", None, False), ("mode", vt/(rs.BETA + 1), False), ("hybrid", None, True)]
    starts += [(f"lognormal{i}", vt*np.exp(2*rng.standard_normal(P)), False) for i in range(NR)] + [(f"prior{i}", vt/rng.gamma(rs.BETA, size=P), False) for i in range(NR)]
    rows = []
    for name, th0, hyb in starts:
        r1 = pw.ias(F, y, rs.SIG, t, rs.BETA, vt, a0, l0, s0, center=False, theta0=th0, hybrid=hyb); r2 = pw.ias(F, y, rs.SIG, t, rs.BETA, vt, a0, l0, s0, center=False, eb=True, theta0=r1["theta"])
        rows.append(dict(start=name, obj=r1["objective"], err=float(100*np.abs(r2["x"] - tr).sum()/np.abs(truth).sum()), ell=r2["ell"], converged=bool(r1["converged"] and r2["converged"])))
    o = np.array([r["obj"] for r in rows]); e = np.array([r["err"] for r in rows]); i3 = int(np.argmin(o[:3])); ia = int(np.argmin(o)); tol = 1e-8*max(1.0, abs(o.min()))
    return dict(m=m, seed=seed, rows=rows, obj3=float(o[i3]), obj_all=float(o[ia]), err3=float(e[i3]), err_all=float(e[ia]), err_oracle=float(e.min()), improved=bool(o[i3] - o[ia] > tol), best_start=rows[ia]["start"],
                distinct_objectives=int(len(np.unique(np.round(o/tol)))), random_reaching_best3_or_better=int((o[3:] <= o[i3] + tol).sum()), not_converged=int(sum(not r["converged"] for r in rows)))

if __name__ == "__main__":
    res = Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 4).map(task, [(m, s) for m in (128, 64, 32) for s in range(10)]); summ = {}
    for m in (128, 64, 32):
        R = [r for r in res if r["m"] == m]; g = lambda k: np.array([r[k] for r in R])
        summ[str(m)] = dict(err3_mean=float(g("err3").mean()), err_all_mean=float(g("err_all").mean()), err_oracle_mean=float(g("err_oracle").mean()), improved=int(g("improved").sum()),
                            error_smaller=int((g("err_all") < g("err3") - 0.1).sum()), error_larger=int((g("err_all") > g("err3") + 0.1).sum()), distinct_objectives_mean=float(g("distinct_objectives").mean()),
                            share_random_reaching_best3=float(g("random_reaching_best3_or_better").sum()/(2*NR*len(R))), not_converged=int(g("not_converged").sum()))
    json.dump(dict(NR=NR, summary=summ, runs=res), open(sys.argv[1], "w"), indent=1)
    for m, v in summ.items(): print("m =", m, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()})
    for r in res:
        if r["improved"]: print("improved:", r["m"], r["seed"], r["best_start"], "objective", round(r["obj3"], 4), "->", round(r["obj_all"], 4), "error", round(r["err3"], 2), "->", round(r["err_all"], 2), "oracle", round(r["err_oracle"], 2))
