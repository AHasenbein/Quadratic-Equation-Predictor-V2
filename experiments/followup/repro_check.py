"""Re-run one stored study (seed 9, Bayesian) and the seed-0 ablation cells from verify_claims.py,
and check the rerun matches the stored values exactly."""
import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, 'results', 'followup')
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)  # every output of the follow-up is written to results/followup/
import json, time
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, 'experiments'))
import verify_claims as vc
from concurrent.futures import ProcessPoolExecutor
def main():
    stored = json.load(open(os.path.join(REPO, 'results', 'verify_claims.json')))
    t0 = time.time()
    with ProcessPoolExecutor(3) as pool:
        fs = pool.submit(vc.run_search, 9, 'optuna', 10000)
        fa = [pool.submit(vc.run_ablation, 0, a, 10000) for a in (0.5, 0.01)]
        abl = [f.result() for f in fa]
        s = fs.result()
    old = next(r for r in stored['searches'] if r['seed'] == 9 and r['method'] == 'optuna')
    old_abl = [r for r in stored['ablation'] if r['seed'] == 0]
    out = {
      'search_seed9_optuna': {k: (s[k], old[k]) for k in ('median_val_mse', 'best_val_mse', 'median_r2', 'best_r2', 'best_params')},
      'search_all_val_mse_max_abs_diff': max(abs(a - b) for a, b in zip(s['all_val_mse'], old['all_val_mse'])),
      'ablation_seed0': [{'new': a, 'stored': next(o for o in old_abl if o['min_abs_a'] == a['min_abs_a'])} for a in abl],
      'seconds': time.time() - t0,
      'note': 'tuples are (rerun, stored)'}
    json.dump(out, open('repro_check.json', 'w'), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))

if __name__ == '__main__':
    main()
