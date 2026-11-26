"""Main-net analysis WITH search (maxVisits=V) on existing packed games; complements kata_features.py, which only reads raw NN outputs (maxVisits=1).
Per analysed position stores the searched winrate and lead (side to move), the visit share and order of the played move, and the raw values.
  python src/kata_search.py --keys table.pkl --visits 32 --out data_proc/search32 [--stride 1] [--limit N]
Shards: list of dicts {key, label, player, color, hd, turns, swr, slead, order, vshare, n_moves}."""
import argparse, glob, json, os, pickle, sys, threading, time
from collections import deque
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kata_features import start_engine, game_query, gtp
from common import BOARD


class Eng:
    def __init__(self, cfg):
        self.proc = start_engine(human=False, cfg=cfg); self.pending = {}; self.done = {}; self.lock = threading.Lock(); threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try: r = json.loads(line)
            except Exception: continue
            qid = r.get('id')
            if qid is None: continue
            if 'error' in r:
                sys.stderr.write(line[:300] + '\n')
                with self.lock: self.pending.pop(qid, None); self.done[qid] = None
                continue
            if 'turnNumber' not in r: continue
            with self.lock:
                st = self.pending.get(qid)
                if st is None: continue
                st['res'][r['turnNumber']] = {'wr': r['rootInfo'].get('winrate'), 'ld': r['rootInfo'].get('scoreLead'), 'mi': [(m['move'], m['visits'], m['order']) for m in r.get('moveInfos', [])], 'v': r['rootInfo'].get('visits')}
                if len(st['res']) == st['n']: self.done[qid] = self.pending.pop(qid)

    def submit(self, qid, moves, hd, turns, visits):
        q = {'id': qid, 'boardXSize': BOARD, 'boardYSize': BOARD, 'analyzeTurns': turns, 'maxVisits': visits, **game_query(moves, hd)}
        with self.lock: self.pending[qid] = {'res': {}, 'n': len(turns)}
        self.proc.stdin.write(json.dumps(q) + '\n')

    def wait(self, qid, timeout=1800):
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.lock:
                if qid in self.done: return self.done.pop(qid)
            time.sleep(0.005)
        return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--keys', required=True); ap.add_argument('--visits', type=int, default=32); ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--cfg', default='analysis.cfg'); ap.add_argument('--window', type=int, default=16); ap.add_argument('--shard', type=int, default=250); a = ap.parse_args()
    from data import Packed
    pk = Packed(); keys = pd.read_pickle(a.keys)['key'].astype(int).tolist(); os.makedirs(a.out, exist_ok=True); done = set()
    for f in glob.glob(os.path.join(a.out, 'search_*.pkl')): done.update(d['key'] for d in pickle.load(open(f, 'rb')))
    keys = [k for k in keys if k not in done]; keys = keys[:a.limit] if a.limit else keys; print(f'{len(keys)} games, {a.visits} visits per position', flush=True)
    e = Eng(a.cfg); fly = deque(); i = n = 0; shard = []; sid = len(glob.glob(os.path.join(a.out, 'search_*.pkl'))); t0 = time.time(); tot = 0
    def flush():
        nonlocal shard, sid
        if shard: pickle.dump(shard, open(os.path.join(a.out, f'search_{sid:04d}.pkl'), 'wb')); sid += 1; shard = []
    while i < len(keys) or fly:
        while i < len(keys) and len(fly) < a.window:
            k = keys[i]; i += 1; mv = pk.game(k)[0]; T = len(mv); hd = int(pk.hd[k]); e.submit(str(k), mv, hd, list(range(T)), a.visits); fly.append((k, mv, hd))
        k, mv, hd = fly.popleft(); r = e.wait(str(k))
        if r is None: print('failed', k, flush=True); continue
        T = len(mv); swr = np.full(T, np.nan, np.float32); sl = np.full(T, np.nan, np.float32); order = np.full(T, -1, np.int16); vs = np.zeros(T, np.float32)
        for t, x in r['res'].items():
            swr[t] = x['wr']; sl[t] = x['ld']; g = gtp(int(mv[t])); tot_v = max(sum(m[1] for m in x['mi']), 1)
            for name, v, o in x['mi']:
                if name == g: order[t] = o; vs[t] = v / tot_v; break
        shard.append({'key': k, 'label': int(pk.label[k]), 'player': int(pk.player[k]), 'color': int(pk.color[k]), 'hd': hd, 'n_moves': T, 'swr': swr, 'slead': sl, 'order': order, 'vshare': vs}); n += 1; tot += T
        if len(shard) >= a.shard: flush()
        if n % 16 == 0 or (i >= len(keys) and not fly):
            el = time.time() - t0; print(f'{n}/{len(keys)} games  {tot * a.visits / el:.0f} visits/s  {el / 60:.1f} min', flush=True)
    flush(); e.proc.stdin.close(); e.proc.wait(timeout=60)


if __name__ == '__main__':
    main()
