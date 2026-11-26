"""Test-day check: which test games also occur in the training set (same move sequence, any SGF header)?
Training games are all unique (verified 2026-11-02), so only test-vs-train needs comparing.
Usage: python src/dup_check.py --tests tests/rank_prediction_test_*.csv [--out data_proc/test_dups.csv]"""
import argparse, hashlib, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import LEVELS, parse_moves
from data import Packed
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def h(moves):
    return hashlib.blake2b(np.ascontiguousarray(moves, np.uint16).tobytes(), digest_size=12).digest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tests', nargs='+', required=True); ap.add_argument('--out', default=os.path.join(ROOT, 'data_proc', 'test_dups.csv'))
    a = ap.parse_args(); t0 = time.time()
    pk = Packed(); mv = np.asarray(pk.moves); ptr = pk.move_ptr
    table = {h(mv[ptr[i]:ptr[i + 1]]): i for i in range(len(pk.label))}
    print(f'hashed {len(pk.label)} training games ({len(table)} unique) in {time.time() - t0:.0f}s', flush=True)
    rows = []; n_test = 0
    for path in a.tests:
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            for k in range(1, int(r['num_games']) + 1):
                s = r.get(f'sgf_{k}')
                if not (isinstance(s, str) and s.strip()): continue
                n_test += 1; g = table.get(h(parse_moves(s)))
                if g is not None:
                    rows.append({'question_id': r['question_id'], 'k': k, 'test_color': r[f'color_{k}'], 'train_game': g, 'train_rank': LEVELS[int(pk.label[g])],
                                 'train_player': int(pk.player[g]), 'train_color': 'W' if pk.color[g] else 'B', 'train_hd': int(pk.hd[g])})
    d = pd.DataFrame(rows)
    print(f'{n_test} test games, {len(d)} found in the training set' + (f' ({d.question_id.nunique()} questions, same colour {(d.test_color == d.train_color).mean() * 100:.1f}%)' if len(d) else ''))
    if len(d):
        d.to_csv(a.out, index=False); print(f'train rank of matched games: {d.train_rank.value_counts().to_dict()}; per matched question: {d.groupby("question_id").size().describe()[["mean", "min", "max"]].round(1).to_dict()}; wrote {a.out}')



if __name__ == '__main__':
    main()
