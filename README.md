# Piecewise-smooth Bayesian inversion with Gaussian process and hierarchical edge-preserving priors

[![License: MIT](https://img.shields.io/badge/License-MIT-success.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25538870.svg)](https://doi.org/10.5281/zenodo.25538870)

This repository contains code to reproduce the results presented in the
article
```bibtex
@article{glaubitz2026piecewise,
  title={Piecewise-smooth {B}ayesian inversion with {G}aussian process and hierarchical edge-preserving priors},
  author={Glaubitz, Jan},
  journal={arXiv preprint arXiv:TODO},
  year={TODO},
}
```

If you find these results useful, please cite the article mentioned above. If you
use the implementations provided here, please **also** cite this repository as
```bibtex
@misc{glaubitz2026piecewiseRepro,
  title={Reproducibility repository for
         "{P}iecewise-smooth {B}ayesian inversion with {G}aussian process and
         hierarchical edge-preserving priors"},
  author={Glaubitz, Jan},
  year={2026},
  howpublished={\url{https://github.com/jglaubitz/2027-piecewiseSmoothPriors-code}},
  doi={10.5281/zenodo.25538870}
}
```

![Deblurring test: GP prior, hierarchical prior, and the proposed prior](reference/deblurring_teaser.png)

## Abstract

Many inverse problems involve unknowns that are smooth except at a few jump discontinuities.
We model such piecewise smooth unknowns as the sum of (i) a smooth part with a Gaussian process prior and (ii) a piecewise constant jump part whose increments follow a hierarchical conditionally Gaussian prior.
Given the variances of the increments, the prior is Gaussian.
For linear forward operators and additive Gaussian noise, maximum a posteriori (MAP) estimation and sampling therefore reduce to Gaussian computations and scalar updates of the variances.
For MAP estimation, we use a block coordinate descent method, known as the iterative alternating sequential algorithm.
For sampling, we derive a Gibbs sampler that draws the smooth and the jump part jointly, rather than in turn.
We select the kernel parameters by empirical Bayes and the scale of the hyperprior from the expected number of jumps.
We extend the framework to images, where the Kronecker structure of the kernel and preconditioned conjugate gradients keep the cost moderate.
Our numerical tests demonstrate that the MAP estimate for the proposed piecewise smoothness-promoting prior has a smaller error than that of total generalized variation and other edge-preserving models.
Moreover, the joint Gibbs sampler needs fewer sweeps per effective sample than samplers for a closely related model.


## Numerical experiments

This repository contains all source code required to reproduce the numerical
experiments presented in the paper.
It is written in [Python](https://www.python.org/) and needs only `numpy`, `scipy`, `matplotlib`, and `PyWavelets`.

To reproduce the numerical experiments, clone this repository and install the packages:
```shell
git clone https://github.com/jglaubitz/2027-piecewiseSmoothPriors-code.git
cd 2027-piecewiseSmoothPriors-code
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
The experiments are organized in stages, which are run by `reproduce.sh`:
```shell
python3 code/paper_numbers.py reference   # prints the tables of the paper from the stored results (see below)
bash reproduce.sh figures                 # draws Figures 2, 6, and 7 from the stored results; a few seconds
bash reproduce.sh local 4                 # all experiments in one dimension except the last row of Table 3, with 4 processes
python3 code/paper_numbers.py out         # the same tables from the new results
```
All output (figures as PDF and PNG, summaries as JSON, chains) goes to the directory `out/`, or to the directory given by the environment variable `OUT`.
Every stage consists of a list of independent tasks (`tasks/STAGE.txt`, one command per line, one core each), followed by a summary.
The second argument of `reproduce.sh` is the number of tasks that run at the same time.

| stage | result in the paper | tasks | cost |
|---|---|---|---|
| `checks` | formulas of Sections 2 to 4 | – | about 1.5 minutes |
| `prior` | Figure 2 | – | seconds |
| `map1d` | Table 1; Figures 1, 3, and 4; counts on the initializations | 8 | about 1 minute |
| `samplers1d` | Table 2; Figure 5 | 16 chains | about 6 minutes |
| `means1d` | Table 3, proposed prior | 30 | about 1 minute |
| `horst1d` | Table 3, model of Horst et al. | 120 chains | about 3 minutes per chain |
| `ct_map` | Section 7.2, MAP estimates; Figure 6 | 70 | about 3 minutes per task of `run_ct.py` (40 tasks), 25 seconds per task of `ct_sensitivity.py` (30 tasks) |
| `ct_chains` | Section 7.2, sampling for the proposed prior; Figure 7 (top) | 4 chains | 0.7 to 1.0 hours per chain |
| `ct_horst` | Section 7.2, model of Horst et al.; Figure 7 (bottom) | 4 chains | 8.6 to 9.2 hours per chain |
| `ct_post` | Figure 7 (after `ct_chains` and `ct_horst`) | – | seconds |

The stage `local` runs `checks`, `prior`, `map1d`, `samplers1d`, `means1d`, and `numbers` (9 minutes with 4 processes on a laptop).
The times of the first five stages were measured with 4 processes on a laptop, those of `ct_map` for one task of each kind on the same laptop; those of `horst1d`, `ct_chains`, and `ct_horst` are those of the runs for the paper on one core of a cluster node.
The column "cost per sweep" of Table 2 is a measured time and depends on the machine and its load.
The chains of `ct_chains` and `ct_horst` are resumable: the same command continues an interrupted chain.

### Running the long stages on a cluster

The task lists can be run as Slurm array jobs with `hpc/array.sbatch` (one task per array task; see the header of that file), followed by the summary of the stage:
```shell
export TASKS=tasks/horst1d.txt OUT=/path/to/scratch VENV=/path/to/venv
mkdir -p $OUT/chains $OUT/means $OUT/horst $OUT/ct $OUT/sens hpc/logs
sbatch -A <account> --export=ALL --array=2-121 hpc/array.sbatch
OUT=/path/to/scratch bash reproduce.sh horst1d-summary       # after all tasks are complete
```
The summary of `ct_chains` was run with a memory limit of 16 GB.

### Stored results

The directory `reference/` holds the summaries of the runs behind the paper, so that all numbers can be compared without rerunning the long stages (`python3 code/paper_numbers.py reference`).
`reproduce.sh` does not write to this directory.

| files in `reference/` | content |
|---|---|
| `prior_draws.json` | numbers on the hyperpriors quoted in Section 2 |
| `deblurring_compare_{128,64,32}.json`, `deblurring_tex.json` | Table 1, all realizations |
| `deblurring_fig.json`, `deblurring_teaser.json` | errors of the estimates shown in Figures 1, 3, and 4 |
| `test_starts.json` | random initializations of the block coordinate descent method |
| `deblurring_samplers.json`, `deblurring_samplers_horst.json`, `deblurring_samplers_time_32.json` | Table 2 |
| `deblurring_parts.json` | numbers on Figure 5 |
| `ours_paper_mean_{128,64,32}.json`, `horst_summary.json` | Table 3 |
| `ct_amp.json`, `ct_sensitivity.json`, `ct_estimates.npz` | Section 7.2, MAP estimates; arrays of Figure 6 |
| `pl_post.{json,npz}`, `h_horst.{json,npz}`, `ct_post_figure.json` | Section 7.2, sampling; arrays of Figure 7 |

The results were computed with Python 3.13.5, numpy 2.5.5, and scipy 1.18.1 (cluster) and with Python 3.10.12, numpy 2.2.6, and scipy 1.15.3 (laptop).
All random seeds are fixed in the code. The MAP estimates that were computed in both environments agreed to the printed digits;
chains may differ between environments, since a difference in the last digit changes the path of a chain.

### Code

| file in `code/` | content |
|---|---|
| `pwsmooth.py` | the proposed method in one dimension: block coordinate descent (Algorithm 3.1), empirical Bayes for the kernel parameters, rule for the scale parameter |
| `run_deblurring.py` | deblurring test, MAP estimates of all methods of Table 1 |
| `run_sampling.py` | deblurring test, Gibbs sampler (Algorithm 4.1) and its variants, diagnostics |
| `run_horst.py`, `run_ct_horst.py` | model and Gibbs sampler of Horst et al. (own implementation) in one and two dimensions |
| `run_ct.py`, `ct_sensitivity.py` | limited-angle CT test: MAP estimates, Gibbs sampler, sensitivity to the parameters |
| `fig_prior.py`, `fig_posterior_parts.py`, `fig_ct.py`, `fig_ct_post.py` | Figures 2, 5, 6, and 7 |
| `test_prior.py`, `test_map.py`, `test_sampling.py`, `test_starts.py` | checks of the formulas; random initializations |
| `ps.py` | grid, hyperpriors, and Gaussian conditionals used by `fig_prior.py` and the checks |
| `paper_numbers.py` | prints the tables of the paper from the summary files |

Every script states its usage in its docstring. Some scripts contain variants that are not part of the paper (e.g., a periodic variant of the deblurring test and further samplers).


## Authors

- [Jan Glaubitz](https://www.janglaubitz.com) (Linköping University, Sweden)


## Disclaimer

Everything is provided as is and without warranty. Use at your own risk!
