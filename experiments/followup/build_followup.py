"""Assemble extra_results.json (everything) and followup.json (what the research site reads) from the
analysis_{a,b,c} outputs."""
import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, 'results', 'followup')
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)  # every output of the follow-up is written to results/followup/
import json
A = json.load(open('analysis_a_curves.json')); B = json.load(open('analysis_b_summary.json')); C = json.load(open('analysis_c_baseline.json'))
r = lambda x, n=5: round(x, n)
T = B['optuna']; Rn = B['random']
out = {
 '_meta': {'note': 'All numbers derived from scripts in this folder; see experiments/followup/README.md. "validation" = repo 80/20 split; "test" = freshly generated data.',
           'sources': {'bestSoFar,anytime,bestConfigPatterns,bestOfStudyValidation': 'analysis_a_curves.py -> analysis_a_curves.json (from results/verify_claims.json, no new training)',
                       'retrain,testSet,perRootType,errorVsDiscriminant,outOfRange': 'analysis_b_retrain.py + summarize_b.py -> analysis_b_summary.json (60 new networks)',
                       'analyticBaseline': 'analysis_c_baseline.py -> analysis_c_baseline.json'}},
 'bestSoFar': [{'trial': p['trial'], 'bayes': r(p['bayesMedian']), 'random': r(p['randomMedian']),
                'bayesMin': r(p['bayesMin']), 'bayesMax': r(p['bayesMax']), 'randomMin': r(p['randomMin']), 'randomMax': r(p['randomMax'])} for p in A['bestSoFar']],
 'studyMedianValMse': [{'seed': s['seed'], 'bayes': r(s['bayes']), 'random': r(s['random'])} for s in A['studyMedianValMse']],
 'fractionOfTrialsBelow': [{'threshold': float(k), 'bayes': r(v['optuna'], 3), 'random': r(v['random'], 3)} for k, v in A['fractionOfTrialsBelow'].items()],
 'startupVsGuided': {'trials1to10': {'bayes': r(A['medianValMseTrials1to10']['optuna'], 4), 'random': r(A['medianValMseTrials1to10']['random'], 4)},
                     'trials11to90': {'bayes': r(A['medianValMseTrials11to90']['optuna'], 4), 'random': r(A['medianValMseTrials11to90']['random'], 4)}},
 'bestOfStudyValidation': {'perSeed': [{k: (r(v) if isinstance(v, float) else v) for k, v in s.items()} for s in A['bestValMse']['perSeed']],
                           'medianBayes': r(A['bestValMse']['medianBayes']), 'medianRandom': r(A['bestValMse']['medianRandom']),
                           'seedsBayesBetter': A['bestValMse']['seedsBayesBetter'], 'wilcoxonP': r(A['bestValMse']['wilcoxonP'], 4)},
 'bestConfigPatterns': A['bestConfigPatterns'],
 'retrain': {'description': 'Best config of each of the 20 stored studies retrained with 3 init seeds (60 networks), same data/split, 60 epochs',
             'storedBestValMseMedian': {'bayes': r(T['storedBestValMseMedian']), 'random': r(Rn['storedBestValMseMedian'])},
             'retrainedValMseMedian': {'bayes': r(T['retrainValMseMedian']), 'random': r(Rn['retrainValMseMedian'])},
             'initSeedMaxOverMinValMse': {'bayesMedian': r(T['initSeedMaxMinValMseRatio']['median'], 2), 'bayesMax': r(T['initSeedMaxMinValMseRatio']['max'], 2),
                                          'randomMedian': r(Rn['initSeedMaxMinValMseRatio']['median'], 2), 'randomMax': r(Rn['initSeedMaxMinValMseRatio']['max'], 2)}},
 'testSet': {name: {'n': (2000 if key == 'validation' else sum(B['testComposition'][key].values())),
                    'bayes': {'mse': r(T[key]['mse']), 'r2': r(T[key]['r2'], 4), 'meanRootError': r(T[key]['meanRootError'], 4), 'elementAccuracyPct': r(T[key]['elementAccuracyPct'], 1), 'equationAccuracyPct': r(T[key]['equationAccuracyPct'], 1)},
                    'random': {'mse': r(Rn[key]['mse']), 'r2': r(Rn[key]['r2'], 4), 'meanRootError': r(Rn[key]['meanRootError'], 4), 'elementAccuracyPct': r(Rn[key]['elementAccuracyPct'], 1), 'equationAccuracyPct': r(Rn[key]['equationAccuracyPct'], 1)}}
             for name, key in (('validationRetrained', 'validation'), ('stratifiedTest', 'test_stratified'), ('uniformTest', 'test_uniform'))},
 'testPairedBayesVsRandom': {k.replace('paired_test_', ''): {'seedsBayesBetter': v['seedsBayesBetter'], 'wilcoxonP': r(v['wilcoxonP'], 3)} for k, v in B.items() if k.startswith('paired_')},
 'perRootType': [{'type': t, 'n': B['testComposition']['test_stratified'][{'two real': 'Two real roots', 'repeated': 'One real root', 'complex': 'Complex roots'}[t]],
                  'mse': r(T['test_stratified']['byType'][t]['mse']), 'mae': r(T['test_stratified']['byType'][t]['mae'], 4),
                  'meanRootError': r(T['test_stratified']['byType'][t]['meanRootError'], 4), 'equationAccuracyPct': r(T['test_stratified']['byType'][t]['equationAccuracyPct'], 1)}
                 for t in ('two real', 'repeated', 'complex')],
 'perRootTypeNote': 'Bayesian-best configs, stratified test set (seed 20000), median over 10 seeds x 3 inits. meanRootError = mean |predicted root - true root| in the complex plane. equationAccuracy = all 4 outputs within 0.1.',
 'errorVsAbsDiscriminant': [{'absDiscLo': b['lo'], 'absDiscHi': (None if b['hi'] >= 1e9 else b['hi']), 'n': b['n'], 'meanRootError': r(b['meanRootError'], 4)} for b in T['errorVsAbsDisc']],
 'errorVsAbsDiscriminantNote': 'Uniform test set (seed 30000), Bayesian-best configs, median over 30 networks.',
 'outOfRange': [{'set': 'in range (stratified test)', 'mse': r(T['test_stratified']['mse']), 'equationAccuracyPct': r(T['test_stratified']['equationAccuracyPct'], 1)},
                {'set': '0.25 <= |a| < 0.5', 'mse': r(T['ood_small_a']['mse'], 3), 'equationAccuracyPct': r(T['ood_small_a']['equationAccuracyPct'], 1)},
                {'set': 'b or c in 10..20 (abs)', 'mse': r(T['ood_wide_bc']['mse'], 3), 'equationAccuracyPct': r(T['ood_wide_bc']['equationAccuracyPct'], 1)}],
 'analyticBaseline': {'formulaFloat64Mse': C['formula_float64']['mse'], 'formulaMaxAbsDiffFromTargets': r(C['formula_float64']['maxAbsError'], 5),
                      'formulaMsPer10k': r(C['formula_float32']['secondsPer10k'] * 1000, 3), 'networkMsPer10k': r(C['summary']['netMedianSecondsPer10k'] * 1000, 2),
                      'networkUsSingleEquation': r(C['summary']['netMedianSecondsSingle'] * 1e6, 1), 'networkTestMseMedian': r(C['summary']['netMedianTestMse']),
                      'note': 'Single CPU thread, torch 2.8.0, Apple M1 (macOS); timings are indicative only. Networks = 10 Bayesian-best configs, init 0.'},
 'bestNetworks': [{'seed': n['seed'], 'arch': n['arch'], 'params': n['params'], 'sizeKB': r(n['sizeKB'], 2), 'testMse': r(n['testMse'])} for n in C['networks_tpe_best_init0']],
}
json.dump(out, open('extra_results.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('bestSoFar',)}, indent=1)[:6000])

# The subset the research site reads (research-site/src/followup.json).
d = out
site = {
 "_source": "Follow-up analysis, Dec 2026: 60 networks retrained from the 20 best configs (3 init seeds each), scored on freshly generated data.",
 "fractionBelow": d["fractionOfTrialsBelow"],
 "startup": d["startupVsGuided"],
 "bestVal": {k: d["bestOfStudyValidation"][k] for k in ("medianBayes", "medianRandom", "seedsBayesBetter", "wilcoxonP")},
 "retrain": d["retrain"],
 "test": d["testSet"],
 "testPaired": d["testPairedBayesVsRandom"],
 "rootType": d["perRootType"],
 "outOfRange": d["outOfRange"],
 "formula": {"mse": d["analyticBaseline"]["formulaFloat64Mse"], "msPer10k": d["analyticBaseline"]["formulaMsPer10k"], "netMsPer10k": d["analyticBaseline"]["networkMsPer10k"]},
 "bestConfigs": d["bestConfigPatterns"],
}
json.dump(site, open('followup.json', 'w'), indent=1)
