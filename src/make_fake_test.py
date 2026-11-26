"""Fake test set in the official format (question_id,num_games,sgf_1..20,color_1..20) built from validation players, for dry runs
of predict_stack.py before the real test files arrive; and a scorer for submissions against its truth.csv.
Usage: python src/make_fake_test.py [--per-level 2 --seed 0 --out data_proc/fake_test]
       python src/make_fake_test.py --score data_proc/fake_test/sub.csv [--out data_proc/fake_test]"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import LEVELS, score_metric
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--per-level', type=int, default=2); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_proc', 'fake_test')); ap.add_argument('--raw', default=os.path.join(ROOT, 'data_raw', 'v11', 'training'))
    ap.add_argument('--proc', default=os.path.join(ROOT, 'data_proc', 'v11')); ap.add_argument('--score', default='', help='submission csv to score against <out>/truth.csv')
    a = ap.parse_args()
    if a.score:
        sub = pd.read_csv(a.score); tr = pd.read_csv(os.path.join(a.out, 'truth.csv')); m = tr.merge(sub, on='question_id', how='left')
        p = m['pred_rank'].map(LEVELS.index).fillna(-9).astype(int).values; t = m['rank'].map(LEVELS.index).astype(int).values; d = np.abs(p - t)
        print(f'fake test {os.path.basename(a.score)}: {len(m)} questions, score {score_metric(p, t):.4f}, exact {(d == 0).mean():.3f}, adjacent {(d == 1).mean():.3f}, missing {(p < 0).sum()}')
        print(' '.join(f'{LEVELS[tt]}->{LEVELS[pp] if pp >= 0 else "?"}' for pp, tt in zip(p, t)))
        return
    g = np.load(os.path.join(a.proc, 'games.npz')); vp = np.load(os.path.join(ROOT, 'data_proc', 'split.npz'))['val_players']
    rng = np.random.default_rng(a.seed); rows, truth, qn = [], [], 0
    for lv in range(len(LEVELS)):
        df = pd.read_csv(os.path.join(a.raw, f'train_{LEVELS[lv]}.csv'))
        mask = (g['level'] == lv) & np.isin(g['player'], vp); players = np.unique(g['player'][mask]); rng.shuffle(players); made = 0
        for p in players:
            gi = np.flatnonzero(mask & (g['player'] == p))
            if len(gi) < 5: continue
            n = int(rng.integers(5, min(20, len(gi)) + 1)); pick = rng.choice(gi, n, replace=False); qn += 1; qid = f'q_{qn:04d}'
            row = {'question_id': qid, 'num_games': n}
            for k in range(1, 21):
                if k <= n:
                    r = df.iloc[int(g['row'][pick[k - 1]])]; assert r['rank'] == LEVELS[lv]
                    row[f'sgf_{k}'] = r['sgf_content']; row[f'color_{k}'] = r['color']
                else:
                    row[f'sgf_{k}'] = ''; row[f'color_{k}'] = ''
            rows.append(row); truth.append({'question_id': qid, 'rank': LEVELS[lv], 'player': int(p)}); made += 1
            if made >= a.per_level: break
    order = rng.permutation(len(rows)); rows = [rows[i] for i in order]; truth = [truth[i] for i in order]
    cols = ['question_id', 'num_games'] + [f'sgf_{k}' for k in range(1, 21)] + [f'color_{k}' for k in range(1, 21)]
    os.makedirs(a.out, exist_ok=True); out = pd.DataFrame(rows)[cols]; out.to_csv(os.path.join(a.out, 'rank_prediction_test_public.csv'), index=False)
    pd.DataFrame(truth).to_csv(os.path.join(a.out, 'truth.csv'), index=False)
    print(f'wrote {len(out)} questions, {int(out.num_games.sum())} games, HD>=2 games {sum(("HD[" in s and int(s.split("HD[")[1][0]) >= 2) for s in out[[f"sgf_{k}" for k in range(1, 21)]].values.ravel() if s)} -> {a.out}')


if __name__ == '__main__':
    main()
