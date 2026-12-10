"""Analysis A: zero-compute analysis of results/verify_claims.json (stored trial order)."""
import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, 'results', 'followup')
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)  # every output of the follow-up is written to results/followup/
import json, numpy as np
from scipy.stats import wilcoxon
d = json.load(open(os.path.join(REPO, 'results', 'verify_claims.json')))
S = {(r['seed'], r['method']): r for r in d['searches']}
seeds = sorted({s for s, _ in S})
out = {}
curves = {}
for m in ('optuna', 'random'):
    bsf = np.array([np.minimum.accumulate(S[(s, m)]['all_val_mse']) for s in seeds])  # seeds x 90
    curves[m] = bsf
out['bestSoFar'] = [{'trial': t + 1,
                     'bayesMedian': float(np.median(curves['optuna'][:, t])), 'bayesMin': float(curves['optuna'][:, t].min()), 'bayesMax': float(curves['optuna'][:, t].max()),
                     'randomMedian': float(np.median(curves['random'][:, t])), 'randomMin': float(curves['random'][:, t].min()), 'randomMax': float(curves['random'][:, t].max())}
                    for t in range(90)]
# trials needed to reach thresholds (per seed), None if never
def first_hit(arr, thr):
    idx = np.where(np.asarray(arr) <= thr)[0]
    return int(idx[0]) + 1 if len(idx) else None
out['trialsToThreshold'] = {}
for thr in (0.05, 0.02, 0.01):
    out['trialsToThreshold'][str(thr)] = {m: [first_hit(S[(s, m)]['all_val_mse'], thr) for s in seeds] for m in ('optuna', 'random')}
# fraction of trials under thresholds, pooled
out['fractionOfTrialsBelow'] = {str(thr): {m: float(np.mean(np.concatenate([np.array(S[(s, m)]['all_val_mse']) <= thr for s in seeds]))) for m in ('optuna', 'random')} for thr in (0.05, 0.02, 0.01)}
# split: first 10 trials (TPE random startup, n_startup_trials=10 default) vs last 80
out['medianValMseTrials1to10'] = {m: float(np.median([S[(s, m)]['all_val_mse'][:10] for s in seeds])) for m in ('optuna', 'random')}
out['medianValMseTrials11to90'] = {m: float(np.median([S[(s, m)]['all_val_mse'][10:] for s in seeds])) for m in ('optuna', 'random')}
# best-of-study comparison (paired)
bb = np.array([S[(s, 'optuna')]['best_val_mse'] for s in seeds]); rb = np.array([S[(s, 'random')]['best_val_mse'] for s in seeds])
w = wilcoxon(bb, rb, alternative='two-sided')
out['bestValMse'] = {'perSeed': [{'seed': s, 'bayes': float(bb[i]), 'random': float(rb[i])} for i, s in enumerate(seeds)],
                     'medianBayes': float(np.median(bb)), 'medianRandom': float(np.median(rb)),
                     'seedsBayesBetter': int((bb < rb).sum()), 'wilcoxonP': float(w.pvalue)}
br = np.array([S[(s, 'optuna')]['best_r2'] for s in seeds]); rr = np.array([S[(s, 'random')]['best_r2'] for s in seeds])
out['bestR2'] = {'medianBayes': float(np.median(br)), 'medianRandom': float(np.median(rr)), 'seedsBayesBetter': int((br > rr).sum()), 'wilcoxonP': float(wilcoxon(br, rr).pvalue)}
mr_b = np.array([S[(s, 'optuna')]['median_r2'] for s in seeds]); mr_r = np.array([S[(s, 'random')]['median_r2'] for s in seeds])
out['medianR2'] = {'medianBayes': float(np.median(mr_b)), 'medianRandom': float(np.median(mr_r))}
out['studyMedianValMse'] = [{'seed': s, 'bayes': S[(s, 'optuna')]['median_val_mse'], 'random': S[(s, 'random')]['median_val_mse']} for s in seeds]
# hyperparameter patterns of best configs
pat = {}
for m in ('optuna', 'random'):
    bp = [S[(s, m)]['best_params'] for s in seeds]
    pat[m] = {'activation': {a: sum(p['activation'] == a for p in bp) for a in ('relu', 'tanh', 'gelu')},
              'layers': {str(k): sum(p['hidden_layers_count'] == k for p in bp) for k in (1, 2, 3)},
              'width': {str(k): sum(p['hidden_layer_size'] == k for p in bp) for k in (8, 16, 24, 32)},
              'dropoutZero': sum(p['dropout'] == 0.0 for p in bp),
              'lrMin': min(p['learning_rate'] for p in bp), 'lrMax': max(p['learning_rate'] for p in bp),
              'lrMedian': float(np.median([p['learning_rate'] for p in bp]))}
out['bestConfigPatterns'] = pat
out['studySeconds'] = {m: {'median': float(np.median([S[(s, m)]['seconds'] for s in seeds])), 'total': float(sum(S[(s, m)]['seconds'] for s in seeds))} for m in ('optuna', 'random')}
json.dump(out, open('analysis_a_curves.json', 'w'), indent=1)
show = {k: v for k, v in out.items() if k != 'bestSoFar'}
print(json.dumps(show, indent=1))
for t in (1, 5, 10, 20, 30, 45, 60, 90):
    r = out['bestSoFar'][t - 1]; print(t, round(r['bayesMedian'], 5), round(r['randomMedian'], 5))
