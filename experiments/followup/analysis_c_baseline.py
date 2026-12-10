"""Analysis C: analytic quadratic formula vs the retrained networks (accuracy + single-thread CPU speed)."""
import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, 'results', 'followup')
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)  # every output of the follow-up is written to results/followup/
import json, time
sys.path.insert(0, REPO)
import numpy as np, torch
torch.set_num_threads(1)
from utils.data import generate_stratified_data
from models.model import QuadraticPredictor
np.random.seed(20_000); test = generate_stratified_data(10000, min_abs_a=0.5)   # same as analysis B test_stratified
X, Y = test['inputs'], test['targets']

def formula(X, dtype):
    a, b, c = (X[:, i].astype(dtype) for i in range(3))
    D = b * b - 4 * a * c
    s = np.sqrt(np.abs(D)); real = D >= 0
    out = np.zeros((len(X), 4), dtype)
    out[:, 0] = np.where(real, (-b + s) / (2 * a), -b / (2 * a)); out[:, 1] = np.where(real, (-b - s) / (2 * a), -b / (2 * a))
    out[:, 2] = np.where(real, 0, s / (2 * a)); out[:, 3] = np.where(real, 0, -s / (2 * a))
    return out

def bench(fn, reps):
    fn(); t = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t) / reps

res = {}
for name, dt in (('float64', np.float64), ('float32', np.float32)):
    P = formula(X, dt)
    res['formula_' + name] = {'mse': float(((P - Y) ** 2).mean()), 'maxAbsError': float(np.abs(P - Y).max()),
                              'secondsPer10k': bench(lambda: formula(X, dt), 50)}
# note: float32 formula error is dominated by near-zero discriminants (repeated roots, sqrt amplifies rounding)
sd = np.load('analysis_b_state_dicts.npz')
B = json.load(open('analysis_b_retrain.json'))
nets = []
Xt = torch.from_numpy(X)
for r in B['runs']:
    if r['method'] != 'optuna' or r['init'] != 0: continue
    p = r['params']; pre = f"optuna_s{r['seed']}_i0__"
    m = QuadraticPredictor([p['hidden_layer_size']] * p['hidden_layers_count'], p['activation'], p['dropout'])
    m.load_state_dict({k[len(pre):]: torch.from_numpy(sd[k]) for k in sd.files if k.startswith(pre)}); m.eval()
    with torch.no_grad():
        P = m(Xt).numpy()
        t10k = bench(lambda: m(Xt), 20)
        x1 = Xt[:1]; t1 = bench(lambda: m(x1), 2000)
    nets.append({'seed': r['seed'], 'arch': f"{p['hidden_layers_count']}x{p['hidden_layer_size']} {p['activation']}",
                 'params': m.count_parameters(), 'sizeKB': m.get_model_size_mb() * 1024,
                 'testMse': float(((P - Y) ** 2).mean()), 'secondsPer10k': t10k, 'secondsSingle': t1})
res['networks_tpe_best_init0'] = nets
res['summary'] = {'netMedianSecondsPer10k': float(np.median([n['secondsPer10k'] for n in nets])),
                  'netMedianSecondsSingle': float(np.median([n['secondsSingle'] for n in nets])),
                  'netMedianTestMse': float(np.median([n['testMse'] for n in nets])),
                  'paramRange': [min(n['params'] for n in nets), max(n['params'] for n in nets)],
                  'threads': torch.get_num_threads(), 'torch': torch.__version__}
json.dump(res, open('analysis_c_baseline.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'networks_tpe_best_init0'}, indent=1))
for n in nets: print(n)
