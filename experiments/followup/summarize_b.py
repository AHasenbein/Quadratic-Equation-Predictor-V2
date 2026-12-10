"""Summarize analysis_b_retrain.json (medians across 10 seeds x 3 inits per method)."""
import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, 'results', 'followup')
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)  # every output of the follow-up is written to results/followup/
import json, numpy as np
from scipy.stats import wilcoxon
d = json.load(open('analysis_b_retrain.json'))
R = d['runs']; out = {}
def med(xs): return float(np.median(xs))
sets = ['validation', 'test_stratified', 'test_uniform', 'ood_small_a', 'ood_wide_bc']
for m in ('optuna', 'random'):
    rr = [r for r in R if r['method'] == m]
    o = {}
    for s in sets:
        e = [r['eval'][s] for r in rr]
        o[s] = {k: med([x[k] for x in e]) for k in ('mse', 'mae', 'r2', 'elementAccuracyPct', 'equationAccuracyPct', 'meanRootError', 'meanRootErrorSwapInvariant', 'p95RootError', 'maxAbsError')}
        o[s]['mseMin'] = float(min(x['mse'] for x in e)); o[s]['mseMax'] = float(max(x['mse'] for x in e))
        o[s]['r2PerOutput'] = [med([x['r2PerOutput'][i] for x in e]) for i in range(4)]
        o[s]['byType'] = {t: {k: med([x['byType'][t][k] for x in e]) for k in ('mse', 'mae', 'meanRootError', 'equationAccuracyPct')}
                          for t in e[0]['byType']}
    e = [r['eval']['test_uniform']['errorVsAbsDisc'] for r in rr]
    o['errorVsAbsDisc'] = [{'lo': e[0][i]['lo'], 'hi': e[0][i]['hi'], 'n': e[0][i]['n'], 'meanRootError': med([x[i]['meanRootError'] for x in e])} for i in range(len(e[0]))]
    o['storedBestValMseMedian'] = med([r['storedBestValMse'] for r in rr])
    o['retrainValMseMedian'] = o['validation']['mse']
    # init-seed spread: per study, max/min ratio of val MSE across 3 inits
    ratios = []
    for s in range(10):
        v = [r['eval']['validation']['mse'] for r in rr if r['seed'] == s]
        ratios.append(max(v) / min(v))
    o['initSeedMaxMinValMseRatio'] = {'median': med(ratios), 'max': float(max(ratios))}
    o['retrainBeatsStoredBest'] = int(sum(r['eval']['validation']['mse'] < r['storedBestValMse'] for r in rr))
    o['paramCountRange'] = [min(r['paramCount'] for r in rr), max(r['paramCount'] for r in rr)]
    o['trainSecondsMedian'] = med([r['trainSeconds'] for r in rr])
    out[m] = o
# paired comparison on test: per seed mean over inits
for s in ('test_stratified', 'test_uniform'):
    b = [np.mean([r['eval'][s]['mse'] for r in R if r['method'] == 'optuna' and r['seed'] == k]) for k in range(10)]
    q = [np.mean([r['eval'][s]['mse'] for r in R if r['method'] == 'random' and r['seed'] == k]) for k in range(10)]
    out['paired_' + s] = {'seedsBayesBetter': int(sum(x < y for x, y in zip(b, q))), 'wilcoxonP': float(wilcoxon(b, q).pvalue),
                          'bayesPerSeed': [float(x) for x in b], 'randomPerSeed': [float(x) for x in q]}
out['testComposition'] = d['testComposition']; out['wallSeconds'] = d['wallSeconds']
json.dump(out, open('analysis_b_summary.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
