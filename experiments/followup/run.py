"""Run the whole December 2026 follow-up in order. Outputs land in results/followup/.

The follow-up was designed after the main study's results were known, so treat it as post-hoc.

    python experiments/followup/run.py            # analyses A, B, C and the summary files
    python experiments/followup/run.py --repro    # also re-run one stored study to check reproducibility
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ['analysis_a_curves.py', 'analysis_b_retrain.py', 'summarize_b.py', 'analysis_c_baseline.py', 'build_followup.py']

if __name__ == '__main__':
    steps = STEPS + (['repro_check.py'] if '--repro' in sys.argv else [])
    for step in steps:
        print(f'== {step}', flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, step)], check=True, stdout=subprocess.DEVNULL)
    print('done: see results/followup/')
