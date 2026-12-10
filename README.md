# Bayesian vs. random hyperparameter search for small networks

Code and results for my Penn State honors research (spring 2025, re-run November 2026). Small PyTorch networks learn to predict the roots of a quadratic from its coefficients (*a*, *b*, *c*), and the study compares Bayesian search (Optuna's TPE sampler) against random search for tuning them.

Write-up: [research.alexhasenbein.com](https://research.alexhasenbein.com)

## Results

- **Typical trials:** across 1,800 trained networks (10 seeds × 2 methods × 90 trials), Bayesian search's median validation MSE was 91.7% lower than random search's (0.0165 vs 0.199), and it was lower on all 10 paired seeds (two-sided Wilcoxon signed-rank, p = 0.002).
- **Best networks:** when the best configuration from each search was retrained from 3 new initializations and scored on 9,999 freshly generated equations, there was no detectable difference between the methods (median test MSE 0.0077 vs 0.0078, Bayesian better on 6 of 10 seeds, p = 0.63).
- **Data:** requiring |*a*| ≥ 0.5 (roots scale as 1/*a*) took a fixed 2×32 ReLU network from R² 0.48 to 0.95 without changing the model.

So in this setting Bayesian search wasted far fewer trials, but it did not find a more accurate final model. See the write-up for the full analysis and its limitations.

## Reproducing

```bash
pip install -r requirements.txt

# Main study: 1,800 networks, |a| ablation, multi-objective (accuracy vs. size) search.
# Writes results/verify_claims.json. About 30 minutes on an 8-core M1.
python experiments/verify_claims.py

# Follow-up (Dec 2026, designed after seeing the main results): best-so-far curves,
# retraining the 20 best configurations on fresh test data, out-of-range tests, and
# the analytic-formula baseline.
# Reads results/verify_claims.json, writes results/followup/.
python experiments/followup/run.py
python experiments/followup/run.py --repro   # also re-runs one stored study to check it matches exactly
```

The stored results were produced on CPU with Python 3.9, torch 2.8.0, optuna 4.6.0, numpy 2.0.2, scikit-learn 1.6.1 and scipy 1.13.1. Every search, dataset and initialization is seeded, and with those versions a re-run reproduces the stored validation losses exactly. Other versions or hardware may differ slightly. Timing numbers (inference speed) will differ by machine.

`experiments/verify_claims.py` writes the design down in its docstring before running (it was not publicly pre-registered): seeds, trial counts, the statistic (each search's median validation MSE over its 90 trials) and the test (two-sided Wilcoxon signed-rank over the 10 paired seeds).

## Dashboard

```bash
python main.py
```

A PyQt6 app for running experiments interactively: generate data, run a Bayesian, random or multi-objective search with live convergence plots and an architecture view, then browse results (trial history, hyperparameter heatmaps, importance, parameter count, model size and inference speed). The study numbers above come from the scripts, not the dashboard.

## Layout

```
experiments/verify_claims.py    main study
experiments/followup/           Dec 2026 follow-up (run.py runs every step in order)
results/verify_claims.json      stored main-study results
results/followup/               stored follow-up results (followup.json is what the write-up reads)
utils/data.py                   data generation: |a| >= 0.5, balanced across two real, repeated and complex roots
utils/optimizer.py              Optuna TPE, random and multi-objective search
utils/runner.py, evaluation.py  training loop and metrics
models/model.py                 the network
config/search_spaces.py         search spaces (the study uses 'small')
main.py, pages/                 PyQt6 dashboard
```

## Earlier run

The first run (spring 2025 honors option) reported a 46.5% reduction with p = 0.002. The code from those runs were never committed and unfortunately only stored locally. This is partially why I decided to do this re run as all that code was lost when my computer wiped itself, and is the reason I heavily use github now. Every other number in this README comes from the re runs since that is all verifiable. The earliest version of this repo is from December 2025, as that is when I decided to reproduce my results. 
I cant determine what bugs the first iteration had of the code but it is safe to assume those results could have been inaccurate.

## How this was built

I decided the research question, ran the original study and reasoned the conclusions. 
For the re-run and follow-up I used AI assisted coding. I verified code ran, and all the results.
To detect bugs and make the study more robust, specifically in the November 2026 and December 2026 re-run and follow ups, I used Claude code to generate code, bug fixes, detect bugs, and experiments/verify_claims.py. 
This was all done with oversight and verification. Claude assisted as well in the write up but every single word on the writeup was reviewed, verified and edited by me, only assisting in wording and making sure everything was valid.
The results are the direct output of the code written and is all deterministic (no generative AI), everything can be re-run in this repo if you'd like to verify.

## License

MIT. See [LICENSE](LICENSE).
