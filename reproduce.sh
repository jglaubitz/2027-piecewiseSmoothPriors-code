#!/bin/bash
# Reproduces the numerical results of the paper, stage by stage.
#
#   usage: ./reproduce.sh STAGE [NPROC]        (NPROC: number of processes for the task lists, default 4)
#
#   STAGE         what it produces                                                      tasks
#   checks        checks of the formulas of Sections 2-4                                -
#   figures       Figures 2, 6, 7 from the stored results in reference/ (seconds)       -
#   prior         Figure 2                                                              -
#   map1d         Table 1, Figures 1, 3, 4, counts on the initializations               tasks/map1d.txt
#   samplers1d    Table 2, Figure 5                                                     tasks/samplers1d.txt
#   means1d       Table 3, rows of the proposed prior                                   tasks/means1d.txt
#   horst1d       Table 3, row of the model of Horst et al.                             tasks/horst1d.txt
#   ct_map        Section 7.2, MAP estimates; Figure 6                                  tasks/ct_map.txt
#   ct_chains     Section 7.2, sampling, proposed prior                                 tasks/ct_chains.txt
#   ct_horst      Section 7.2, sampling, model of Horst et al.                          tasks/ct_horst.txt
#   ct_post       Figure 7 (needs ct_chains and ct_horst)                               -
#   numbers       prints the tables and numbers of the paper from the files in $OUT     -
#   local         checks, prior, map1d, samplers1d, means1d, numbers
#
# STAGE-summary (e.g. horst1d-summary) skips the task list and runs only the summary of a stage; use it after the task list
# was run elsewhere (hpc/array.sbatch). All output goes to $OUT (default: out/); nothing in reference/ is overwritten.
set -e
cd "$(dirname "$0")"
STAGE=${1:?usage: ./reproduce.sh STAGE [NPROC]}; NPROC=${2:-4}
export OUT=${OUT:-out} PY=${PY:-python3}
export PYTHONPATH="code${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
[ "$STAGE" = numbers ] || mkdir -p "$OUT/chains" "$OUT/means" "$OUT/horst" "$OUT/ct" "$OUT/sens"

run_tasks() {        # every line of the task list that is not a comment is one command; NPROC of them run at the same time
    case "$STAGE" in *-summary) return;; esac
    echo "== tasks/$1.txt: $(grep -vc '^#' "tasks/$1.txt") tasks, $NPROC at a time"
    grep -v '^#' "tasks/$1.txt" | xargs -P "$NPROC" -I{} sh -c '{}' > "$OUT/log_$1.txt" 2>&1 || { echo "a task failed, see $OUT/log_$1.txt"; exit 1; }
}

stage() {
case "$1" in
checks)
    for t in test_prior test_map test_sampling; do echo "== $t.py"; $PY code/$t.py > "$OUT/log_$t.txt"; tail -n 3 "$OUT/log_$t.txt"; done
    echo "== run_horst.py check"; $PY code/run_horst.py "$OUT/chains/x" check;;
figures)
    $PY code/fig_prior.py "$OUT/prior_draws"
    $PY code/fig_ct.py reference/ct_estimates.npz "$OUT/ct_figure"
    $PY code/fig_ct_post.py reference/pl_post.npz reference/h_horst.npz "$OUT/ct_post_figure";;
prior)
    $PY code/fig_prior.py "$OUT/prior_draws";;
map1d)
    run_tasks map1d
    case "$STAGE" in *-summary) ;; *) $PY code/test_starts.py "$OUT/test_starts.json" 10 "$NPROC";; esac
    $PY code/run_deblurring.py "$OUT/deblurring" oracle
    $PY code/run_deblurring.py "$OUT/deblurring" tex
    $PY code/run_deblurring.py "$OUT/deblurring" fig
    $PY code/run_deblurring.py "$OUT/deblurring" teaser;;
samplers1d)
    run_tasks samplers1d
    $PY code/run_sampling.py "$OUT/chains/s" summary "$OUT/deblurring_samplers"
    $PY code/fig_posterior_parts.py "$OUT/chains/s" "$OUT/deblurring_parts"
    $PY code/run_horst.py "$OUT/deblurring_samplers" time 60 32;;
means1d)
    run_tasks means1d
    for m in 128 64 32; do $PY code/run_sampling.py "$OUT/means/ours_paper" mean $m; cp "$OUT/means/ours_paper_mean_$m.json" "$OUT/"; done;;
horst1d)
    run_tasks horst1d
    $PY code/run_horst.py "$OUT/horst/" runsum "$OUT/horst_summary.json";;
ct_map)
    run_tasks ct_map
    $PY code/run_ct.py "$OUT/ct/ct" collect "$OUT/ct"
    $PY code/ct_sensitivity.py "$OUT/sens" collect "$OUT/ct_sensitivity.json"
    cp "$OUT/ct/ct_a0.5_s0.npz" "$OUT/ct_estimates.npz"
    $PY code/fig_ct.py "$OUT/ct_estimates.npz" "$OUT/ct_figure";;
ct_chains)
    run_tasks ct_chains
    E="$OUT/ct_estimates.npz"; [ -f "$E" ] || E=reference/ct_estimates.npz       # MAP estimate of the first realization (stage ct_map)
    $PY code/run_ct.py "$OUT/chains/pl" post "$OUT/pl" "$E";;
ct_horst)
    run_tasks ct_horst
    $PY code/run_ct_horst.py "$OUT/chains/h" post "$OUT/h" 0.25;;
ct_post)
    $PY code/fig_ct_post.py "$OUT/pl_post.npz" "$OUT/h_horst.npz" "$OUT/ct_post_figure";;
numbers)
    $PY code/paper_numbers.py "$OUT";;
*)  echo "unknown stage: $1"; exit 1;;
esac
}

case "$STAGE" in
local) for s in checks prior map1d samplers1d means1d numbers; do echo "==== $s"; stage $s; done;;
*)     stage "${STAGE%-summary}";;
esac
