"""Analysis B: retrain the best config of each of the 20 stored studies (10 seeds x {TPE, random}) with
3 init seeds each, on that seed's exact training split, then evaluate on (1) the original validation split,
(2) a fresh stratified test set, (3) a uniform (natural-distribution) test set, (4) two out-of-range sets.
Outputs go to results/followup/."""
import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, 'results', 'followup')
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)  # every output of the follow-up is written to results/followup/
import json, time
sys.path.insert(0, REPO)
import numpy as np

N_SAMPLES, EPOCHS, BATCH = 10000, 60, 64
INIT_SEEDS = [0, 1, 2]
TEST_STRAT_SEED, TEST_UNIF_SEED, OOD_SEED = 20_000, 30_000, 40_000
TOL = 0.1

def make_tests():
    from utils.data import generate_stratified_data, generate_data, make_target, _as_float32
    np.random.seed(TEST_STRAT_SEED); strat = generate_stratified_data(N_SAMPLES, min_abs_a=0.5)
    np.random.seed(TEST_UNIF_SEED); unif = generate_data(N_SAMPLES, min_abs_a=0.5)
    rng = np.random.RandomState(OOD_SEED)
    def build(a, b, c):
        X, Y = [], []
        for ai, bi, ci in zip(a, b, c):
            ai, bi, ci = _as_float32(ai, bi, ci)
            t, _ = make_target(ai, bi, ci); X.append([ai, bi, ci]); Y.append(t)
        return {'inputs': np.array(X, np.float32), 'targets': np.array(Y, np.float32)}
    n = 5000
    # OOD-1: small leading coefficient 0.25 <= |a| < 0.5 (excluded from training), b,c in training range
    a = rng.uniform(0.25, 0.5, n) * rng.choice([-1, 1], n)
    ood_a = build(a, rng.uniform(-10, 10, n), rng.uniform(-10, 10, n))
    # OOD-2: b,c in [-20,20] but outside [-10,10] on at least one coefficient, |a| in [0.5,10]
    bs, cs, As = [], [], []
    while len(bs) < n:
        b, c = rng.uniform(-20, 20), rng.uniform(-20, 20)
        if abs(b) > 10 or abs(c) > 10:
            bs.append(b); cs.append(c); As.append(rng.uniform(0.5, 10) * rng.choice([-1, 1]))
    ood_bc = build(As, bs, cs)
    return {'test_stratified': strat, 'test_uniform': unif, 'ood_small_a': ood_a, 'ood_wide_bc': ood_bc}

def root_types(X):
    from utils.data import classify_roots
    return np.array([classify_roots(float(a), float(b), float(c)) for a, b, c in X])

def metrics(P, Y, X):
    from sklearn.metrics import r2_score
    from utils.data import TWO_REAL, ONE_REAL, COMPLEX
    err = P - Y
    # complex-root error: |pred root - true root| in the complex plane, averaged over r1, r2
    r1 = np.hypot(err[:, 0], err[:, 2]); r2 = np.hypot(err[:, 1], err[:, 3])
    rootErr = (r1 + r2) / 2
    # swap-invariant version (pair predicted r1 with true r2 and vice versa)
    s1 = np.hypot(P[:, 0] - Y[:, 1], P[:, 2] - Y[:, 3]); s2 = np.hypot(P[:, 1] - Y[:, 0], P[:, 3] - Y[:, 2])
    rootErrSwapInv = np.minimum(rootErr, (s1 + s2) / 2)
    eqOk = (np.abs(err) < TOL).all(axis=1)
    out = {'n': int(len(Y)), 'mse': float((err ** 2).mean()), 'mae': float(np.abs(err).mean()),
           'r2': float(r2_score(Y, P)), 'r2PerOutput': [float(x) for x in r2_score(Y, P, multioutput='raw_values')],
           'elementAccuracyPct': float((np.abs(err) < TOL).mean() * 100), 'equationAccuracyPct': float(eqOk.mean() * 100),
           'meanRootError': float(rootErr.mean()), 'meanRootErrorSwapInvariant': float(rootErrSwapInv.mean()),
           'p95RootError': float(np.percentile(rootErr, 95)), 'maxAbsError': float(np.abs(err).max())}
    T = root_types(X)
    out['byType'] = {}
    for name, key in ((TWO_REAL, 'two real'), (ONE_REAL, 'repeated'), (COMPLEX, 'complex')):
        m = T == name
        if m.sum() == 0: continue
        out['byType'][key] = {'n': int(m.sum()), 'mse': float((err[m] ** 2).mean()), 'mae': float(np.abs(err[m]).mean()),
                              'meanRootError': float(rootErr[m].mean()), 'equationAccuracyPct': float(eqOk[m].mean() * 100)}
    # error vs |discriminant| (scaled the same way as the repo's classifier)
    a, b, c = X[:, 0].astype(float), X[:, 1].astype(float), X[:, 2].astype(float)
    D = b * b - 4 * a * c
    out['_rootErr'] = rootErr; out['_D'] = D
    return out

def train_eval(job):
    import torch
    torch.set_num_threads(1)
    from models.model import QuadraticPredictor, ModelTrainer
    from utils.runner import ExperimentRunner
    sys.path.insert(0, os.path.join(REPO, 'experiments'))
    from verify_claims import _make_data
    seed, method, init, params, tests = job['seed'], job['method'], job['init'], job['params'], job['tests']
    data = _make_data(seed, N_SAMPLES, 0.5)               # identical to the stored study's data
    runner = ExperimentRunner(seed=1000 + 10 * seed + init)  # seeds torch/np for init + shuffling
    tl, vl = runner._create_data_loaders(data, BATCH)
    model = QuadraticPredictor([params['hidden_layer_size']] * params['hidden_layers_count'],
                               activation=params['activation'], dropout=params['dropout'])
    tr = ModelTrainer(model, learning_rate=params['learning_rate'])
    t0 = time.time()
    for _ in range(EPOCHS): tr.train_epoch(tl)
    train_s = time.time() - t0
    model.eval()
    res = {'seed': seed, 'method': method, 'init': init, 'params': params, 'paramCount': model.count_parameters(),
           'trainSeconds': train_s, 'eval': {}}
    split = int(len(data['inputs']) * 0.8)
    sets = {'validation': {'inputs': data['inputs'][split:], 'targets': data['targets'][split:]}, **tests}
    with torch.no_grad():
        for name, s in sets.items():
            P = model(torch.from_numpy(s['inputs'])).numpy()
            m = metrics(P, s['targets'], s['inputs'])
            rootErr, D = m.pop('_rootErr'), m.pop('_D')
            if name == 'test_uniform':
                edges = [0, 0.5, 2, 8, 32, 128, 1e9]
                absD = np.abs(D)
                m['errorVsAbsDisc'] = [{'lo': edges[i], 'hi': edges[i + 1], 'n': int(((absD >= edges[i]) & (absD < edges[i + 1])).sum()),
                                        'meanRootError': float(rootErr[(absD >= edges[i]) & (absD < edges[i + 1])].mean())}
                                       for i in range(len(edges) - 1) if ((absD >= edges[i]) & (absD < edges[i + 1])).sum() > 0]
            res['eval'][name] = m
    res['state_dict'] = {k: v.numpy() for k, v in model.state_dict().items()}
    return res

def main():
    from concurrent.futures import ProcessPoolExecutor
    t_start = time.time()
    stored = json.load(open(os.path.join(REPO, 'results', 'verify_claims.json')))
    tests = make_tests()
    jobs = [{'seed': r['seed'], 'method': r['method'], 'init': i, 'params': r['best_params'], 'tests': tests,
             'stored_best_val_mse': r['best_val_mse']}
            for r in sorted(stored['searches'], key=lambda r: (r['method'], r['seed'])) for i in INIT_SEEDS]
    workers = int(os.environ.get('WORKERS', 5))
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(train_eval, jobs))
    for r, j in zip(results, jobs): r['storedBestValMse'] = j['stored_best_val_mse']
    np.savez('analysis_b_state_dicts.npz', **{f"{r['method']}_s{r['seed']}_i{r['init']}__{k}": v
                                              for r in results for k, v in r['state_dict'].items()})
    for r in results: r.pop('state_dict')
    # dataset composition check
    comp = {name: {k: int(v) for k, v in zip(*np.unique(root_types(s['inputs']), return_counts=True))} for name, s in tests.items()}
    json.dump({'config': {'N_SAMPLES': N_SAMPLES, 'EPOCHS': EPOCHS, 'BATCH': BATCH, 'INIT_SEEDS': INIT_SEEDS,
                          'TEST_STRAT_SEED': TEST_STRAT_SEED, 'TEST_UNIF_SEED': TEST_UNIF_SEED, 'OOD_SEED': OOD_SEED,
                          'TOL': TOL, 'workers': workers},
               'testComposition': comp, 'runs': results, 'wallSeconds': time.time() - t_start},
              open('analysis_b_retrain.json', 'w'), indent=1)
    print('done', time.time() - t_start, 's;', comp)

if __name__ == '__main__':
    main()
