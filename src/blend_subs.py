"""Average the question probabilities of several predict_stack.py runs (natural prior, the *_probs.npz next to each --out) and write the submissions.
  python src/blend_subs.py --probs submission_rank_probs.npz submission_fixed_probs.npz --tests tests/rank_prediction_test_*.csv --stack runs/cv_AB_v5 --out submission_blend.csv
--weights w1 w2 ...: weighted mean instead of the plain mean. --alpha a: also <out>_a<a>.csv with the natural prior divided out to the power a.
Also writes <out>_uniform.csv: the same probabilities with the natural prior of the stacker's players divided out."""
import argparse, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LEVELS, decide


def write(qids, Q, tests, out):
    pred = dict(zip(qids, decide(Q))); want = [q for t in tests for q in pd.read_csv(t)['question_id']]; missing = [q for q in want if q not in pred]
    assert not missing, f'{len(missing)} test questions have no probabilities (e.g. {missing[:5]}); until 2026-11-08 these were silently answered {LEVELS[3]}'   # review 2026-11-08
    rows = [[q, LEVELS[int(pred[q])]] for q in want]
    d = pd.DataFrame(rows, columns=['question_id', 'pred_rank']); d.to_csv(out, index=False); print(f'wrote {out} ({len(d)} rows); distribution {d.pred_rank.value_counts().to_dict()}', flush=True)
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--probs', nargs='+', required=True); ap.add_argument('--tests', nargs='+', required=True); ap.add_argument('--stack', required=True); ap.add_argument('--out', required=True); ap.add_argument('--weights', nargs='+', type=float, help='one weight per --probs file (default: equal)')
    ap.add_argument('--alpha', type=float, help='also write <out>_a<alpha>.csv: the natural prior divided out to the power alpha (0 = natural, 1 = uniform; 0.5 = the hedge of PLAN 2026-11-06)'); a = ap.parse_args()
    Z = [np.load(p, allow_pickle=False) for p in a.probs]; qids = Z[0]['qid']
    for z, p in zip(Z, a.probs): assert (z['qid'] == qids).all(), f'{p}: other questions than {a.probs[0]}'
    w = np.asarray(a.weights if a.weights else [1.] * len(Z), float); assert len(w) == len(Z), 'one weight per --probs file'; w = w / w.sum()
    Q = sum(wi * z['probs'] for wi, z in zip(w, Z)); d = write(qids, Q, a.tests, a.out)
    for z, p in zip(Z, a.probs): print(f'{p}: same answer as the blend on {(decide(z["probs"]) == decide(Q)).mean():.3f} of {len(qids)} questions', flush=True)
    prior = np.asarray(json.load(open(os.path.join(a.stack, 'meta.json')))['prior_natural_players']); U = Q / prior; U /= U.sum(1, keepdims=True)
    write(qids, U, a.tests, os.path.splitext(a.out)[0] + '_uniform.csv')
    if a.alpha is not None:
        H = Q / prior ** a.alpha; H /= H.sum(1, keepdims=True); write(qids, H, a.tests, os.path.splitext(a.out)[0] + f'_a{a.alpha:g}.csv')


if __name__ == '__main__':
    main()
