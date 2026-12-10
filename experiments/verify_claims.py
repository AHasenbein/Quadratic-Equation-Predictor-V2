"""
Experiment that tests the project's headline claims.

Design (written down before running, not publicly pre-registered; do not tune seeds or
settings to hit a target):

A. Bayesian (Optuna TPE) vs random search
   - 10 seeds x 2 methods x 90 trials = 1,800 networks, 60 epochs each.
   - Each seed generates one stratified dataset (|a| >= 0.5) shared by both methods.
   - Per study statistic: median validation MSE across its 90 trials.
   - Test: two-sided Wilcoxon signed-rank on the 10 paired (seed) medians.
   - Effect: % reduction of the median-over-seeds of those study medians.

B. R² ablation: fixed architecture, 60 epochs, min |a| = 0.01 vs 0.5, 3 seeds each.

C. Multi-objective (validation MSE vs model size) study, 90 trials; Pareto front saved.

Usage:
    python experiments/verify_claims.py --time-one      # time one network
    python experiments/verify_claims.py                 # full run -> results/
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SEEDS = list(range(10))
TRIALS = 90
EPOCHS = 60
SEARCH_SPACE = 'small'
ABLATION_SEEDS = [0, 1, 2]
ABLATION_ARCH = {'hidden_layers': [32, 32], 'activation': 'relu', 'learning_rate': 1e-3}
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')


def _setup_worker():
    import torch
    import optuna
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def _make_data(seed, samples, min_abs_a):
    import numpy as np
    from utils.data import generate_stratified_data
    np.random.seed(10_000 + seed)  # data seed independent of search randomness
    return generate_stratified_data(samples, min_abs_a=min_abs_a)


def run_search(seed, method, samples):
    """Part A task: one full study for one (seed, method)."""
    _setup_worker()
    import numpy as np
    from utils.runner import ExperimentRunner
    from config.search_spaces import get_search_space

    data = _make_data(seed, samples, 0.5)
    runner = ExperimentRunner(seed=seed)
    t0 = time.time()
    res = runner.run_optimization(data, get_search_space(SEARCH_SPACE), method,
                                  n_trials=TRIALS, epochs_per_trial=EPOCHS)
    if method == 'optuna':
        losses = [t.value for t in res['study'].trials if t.value is not None]
        r2s = [t.user_attrs['metrics']['r2'] for t in res['study'].trials if 'metrics' in t.user_attrs]
    else:
        losses = [t['loss'] for t in res['all_trials']]
        r2s = [t['metrics']['r2'] for t in res['all_trials']]
    return {
        'seed': seed, 'method': method, 'n_networks': len(losses),
        'median_val_mse': float(np.median(losses)), 'best_val_mse': float(np.min(losses)),
        'median_r2': float(np.median(r2s)), 'best_r2': float(np.max(r2s)),
        'all_val_mse': [float(x) for x in losses],
        'best_params': {k: (v.item() if hasattr(v, 'item') else v) for k, v in res['best_params'].items()},
        'seconds': time.time() - t0,
    }


def run_ablation(seed, min_abs_a, samples):
    """Part B task: fixed architecture trained on data with a given min |a|."""
    _setup_worker()
    import numpy as np
    import torch
    from models.model import QuadraticPredictor, ModelTrainer
    from utils.runner import ExperimentRunner
    from utils.evaluation import evaluate

    data = _make_data(seed, samples, min_abs_a)
    runner = ExperimentRunner(seed=seed)
    train_loader, val_loader = runner._create_data_loaders(data)
    model = QuadraticPredictor(hidden_layers=ABLATION_ARCH['hidden_layers'], activation=ABLATION_ARCH['activation'])
    trainer = ModelTrainer(model, learning_rate=ABLATION_ARCH['learning_rate'])
    for _ in range(EPOCHS):
        trainer.train_epoch(train_loader)
    m = evaluate(model, val_loader, with_efficiency=False)
    return {'seed': seed, 'min_abs_a': min_abs_a, 'r2': float(m['r2']), 'val_mse': float(m['loss']),
            'max_abs_target': float(np.abs(data['targets']).max())}


def run_pareto(samples):
    """Part C task: multi-objective study (val MSE vs model size)."""
    _setup_worker()
    from utils.runner import ExperimentRunner
    from config.search_spaces import get_search_space

    data = _make_data(0, samples, 0.5)
    res = ExperimentRunner(seed=0).run_optimization(data, get_search_space(SEARCH_SPACE), 'multi_objective',
                                                    n_trials=TRIALS, epochs_per_trial=EPOCHS)
    front = sorted(({'params': p['params'], 'val_mse': p['loss'], 'model_size_kb': p['model_size_mb'] * 1024}
                    for p in res['pareto_front']), key=lambda d: d['model_size_kb'])
    all_trials = [{'params': t.params, 'val_mse': t.values[0], 'model_size_kb': t.values[1] * 1024}
                  for t in res['study'].trials if t.values]
    return {'pareto_front': front, 'all_trials': all_trials}


def time_one(samples):
    _setup_worker()
    from models.model import QuadraticPredictor, ModelTrainer
    from utils.runner import ExperimentRunner
    data = _make_data(0, samples, 0.5)
    tl, _ = ExperimentRunner(0)._create_data_loaders(data)
    for arch in ([8], [32, 32, 32]):
        model = QuadraticPredictor(hidden_layers=arch)
        trainer = ModelTrainer(model)
        t0 = time.time()
        for _ in range(EPOCHS):
            trainer.train_epoch(tl)
        print(f"samples={samples} arch={arch}: {time.time() - t0:.1f}s for {EPOCHS} epochs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', type=int, default=6000)
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--time-one', action='store_true')
    args = ap.parse_args()

    if args.time_one:
        time_one(args.samples)
        return

    os.makedirs(RESULTS_DIR, exist_ok=True)
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pareto_f = pool.submit(run_pareto, args.samples)
        search_fs = [pool.submit(run_search, s, m, args.samples) for s in SEEDS for m in ('optuna', 'random')]
        abl_fs = [pool.submit(run_ablation, s, a, args.samples) for s in ABLATION_SEEDS for a in (0.01, 0.5)]
        searches = []
        for f in search_fs:
            r = f.result()
            searches.append(r)
            print(f"[A] seed={r['seed']} {r['method']:6s} median MSE={r['median_val_mse']:.4f} "
                  f"({r['seconds']:.0f}s)", flush=True)
        ablation = [f.result() for f in abl_fs]
        pareto = pareto_f.result()

    from scipy.stats import wilcoxon
    import numpy as np
    by = {(r['seed'], r['method']): r for r in searches}
    bayes = np.array([by[(s, 'optuna')]['median_val_mse'] for s in SEEDS])
    rand = np.array([by[(s, 'random')]['median_val_mse'] for s in SEEDS])
    test = wilcoxon(bayes, rand, alternative='two-sided')
    summary = {
        'design': {'seeds': SEEDS, 'trials_per_study': TRIALS, 'epochs': EPOCHS, 'search_space': SEARCH_SPACE,
                   'data_samples': args.samples, 'min_abs_a': 0.5, 'loss': 'MSE', 'batch_size': 64},
        'total_networks_part_a': int(sum(r['n_networks'] for r in searches)),
        'median_of_study_medians': {'optuna': float(np.median(bayes)), 'random': float(np.median(rand))},
        'pct_reduction_median': float(100 * (1 - np.median(bayes) / np.median(rand))),
        'seeds_where_bayes_better': int((bayes < rand).sum()),
        'wilcoxon_p_two_sided': float(test.pvalue),
        'ablation_r2_mean': {str(a): float(np.mean([r['r2'] for r in ablation if r['min_abs_a'] == a]))
                             for a in (0.01, 0.5)},
        'pareto_front_size': len(pareto['pareto_front']),
        'wall_clock_minutes': (time.time() - started) / 60,
        'finished_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    with open(os.path.join(RESULTS_DIR, 'verify_claims.json'), 'w') as f:
        json.dump({'summary': summary, 'searches': searches, 'ablation': ablation, 'pareto': pareto}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
