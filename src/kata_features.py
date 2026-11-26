"""Extract per-move KataGo features with the analysis engine (maxVisits=1 => raw NN).
For each game and each turn t (position before move t): main-net policy prob of the actual move,
its rank in the policy, raw winrate/lead (side to move), and human-SL policy prob of the actual
move under several rank profiles. Output: pickle shards of dicts under data_proc/kata/.

Usage (training games, subsampled per player):
  python src/kata_features.py --games-per-player 6 --profiles rank_8k rank_2k rank_2d rank_6d --out data_proc/kata
Usage (official test csv):
  python src/kata_features.py --test tests/rank_prediction_test_public.csv --out data_proc/kata_test_public
Requires: katago/bin/katago (CUDA build), katago/kata1-b18c384nbt.bin.gz, katago/b18c384nbt-humanv0.bin.gz"""
import argparse, json, os, pickle, subprocess, sys, threading, time, glob
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import parse_moves, BOARD, NPTS, parse_handicap, setup_first
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
KG = os.path.join(ROOT, 'katago')
GTP_COLS = 'ABCDEFGHJKLMNOPQRST'


def nvidia_lib_path():
    # cuDNN / cuBLAS wheels of the running Python environment (torch cu12x)
    base = glob.glob(os.path.join(sys.prefix, 'lib', 'python*', 'site-packages', 'nvidia'))[0]
    return ':'.join(os.path.join(base, d, 'lib') for d in ('cudnn', 'cublas', 'cuda_runtime', 'cuda_nvrtc'))


KATAGO_BIN = os.path.join(KG, 'bin', 'squashfs-root', 'usr', 'bin', 'katago')  # extracted AppImage (no FUSE here)
KATAGO_LIB = os.path.join(KG, 'bin', 'squashfs-root', 'usr', 'lib')


def start_engine(human=True, main_model='kata1-b18c384nbt.bin.gz', cfg='analysis.cfg'):
    cmd = [KATAGO_BIN, 'analysis', '-config', os.path.join(KG, cfg),
           '-model', os.path.join(KG, main_model)]
    if human and 'human' not in main_model:
        cmd += ['-human-model', os.path.join(KG, 'b18c384nbt-humanv0.bin.gz')]
    env = dict(os.environ, LD_LIBRARY_PATH=KATAGO_LIB + ':' + nvidia_lib_path() + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.path.join(KG, 'engine.log'), 'a'), env=env, text=True, bufsize=1)


def gtp(p):
    r, c = divmod(int(p), BOARD)
    return f'{GTP_COLS[c]}{BOARD - r}'


def moves_to_gtp(moves, first=0):
    return [['B' if (i + first) % 2 == 0 else 'W', gtp(p)] for i, p in enumerate(moves)]


def sym_points(p, s):
    """Apply board symmetry s (0..7) to row-major point indices."""
    r, c = np.divmod(np.asarray(p, int), BOARD)
    if s & 4: r, c = c, r
    if s & 1: r = BOARD - 1 - r
    if s & 2: c = BOARD - 1 - c
    return r * BOARD + c


def game_query(moves, hd=0, sym=0):
    """Query fields describing the game: handicap stones, White to start, komi 0.5 for HD>=2 (dataset v1.1 convention)."""
    setup, first = setup_first(int(hd))
    q = {'moves': moves_to_gtp(moves, first), 'rules': 'chinese', 'komi': 0.5 if hd >= 2 else 7.5}
    if hd >= 2:
        q['initialStones'] = [['B', gtp(p)] for p in sym_points(setup, sym)]; q['initialPlayer'] = 'W'
    return q


class Extractor:
    def __init__(self, profiles, main_model='kata1-b18c384nbt.bin.gz', skip_main=False, cfg='analysis.cfg', sym=0):
        self.profiles = list(profiles); self.skip_main = skip_main; self.sym = sym
        self.proc = start_engine(human=bool(self.profiles), main_model=main_model, cfg=cfg)
        self.pending = {}
        self.lock = threading.Lock()
        self.reader = threading.Thread(target=self._read, daemon=True); self.reader.start()
        self.done = {}

    def _read(self):
        for line in self.proc.stdout:
            try:
                r = json.loads(line)
            except Exception:
                continue
            qid = r.get('id')
            if qid is None:
                continue
            if 'error' in r or 'warning' in r and 'turnNumber' not in r:
                sys.stderr.write(line[:300] + '\n')
                if 'error' in r:
                    with self.lock:
                        self.pending.pop(qid, None); self.done[qid] = None
                continue
            with self.lock:
                st = self.pending.get(qid)
                if st is None:
                    continue
                st['results'][r['turnNumber']] = r
                if len(st['results']) == st['nturns']:
                    self.done[qid] = self.pending.pop(qid)

    def submit(self, key, moves, profile, hd=0):
        """One query = one game x one profile, all turns."""
        qid = f'{key}|{profile or "main"}'
        T = len(moves)
        q = {'id': qid, 'boardXSize': BOARD, 'boardYSize': BOARD, 'analyzeTurns': list(range(T)), 'maxVisits': 1, 'includePolicy': True, **game_query(moves, hd, self.sym)}
        if profile:
            q['overrideSettings'] = {'humanSLProfile': profile}
        with self.lock:
            self.pending[qid] = {'results': {}, 'nturns': T, 'moves': moves}
        self.proc.stdin.write(json.dumps(q) + '\n')
        return qid

    def collect(self, qids, timeout=3600):
        t0 = time.time()
        while True:
            with self.lock:
                if all(q in self.done for q in qids):
                    return [self.done.pop(q) for q in qids]
            if time.time() - t0 > timeout:
                raise TimeoutError
            time.sleep(0.01)

    def close(self):
        try:
            self.proc.stdin.close(); self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()


def features_from_results(moves, main, humans):
    """main: dict turn->response (main policy); humans: list of such dicts (one per profile)."""
    T = len(moves)
    p_main = np.full(T, np.nan, np.float32); rank_main = np.full(T, -1, np.int16)
    wr = np.full(T, np.nan, np.float32); lead = np.full(T, np.nan, np.float32)
    p_hum = np.full((T, len(humans)), np.nan, np.float32)
    # extra per-move stats (stored since 2026-11-01; older shards lack them): policy entropy / top-1 of the main net,
    # entropy / top-1 / rank of the played move under each human profile, and the score stdev of the main net
    ent_main = np.full(T, np.nan, np.float32); top1_main = np.full(T, np.nan, np.float32); sstd = np.full(T, np.nan, np.float32)
    ent_hum = np.full((T, len(humans)), np.nan, np.float32); top1_hum = np.full((T, len(humans)), np.nan, np.float32); rank_hum = np.full((T, len(humans)), -1, np.int16)
    ent = lambda p: float(-(p[p > 0] * np.log(p[p > 0])).sum())
    for t in range(T):
        r = main.get(t)
        if r is None:
            continue
        pol = np.asarray(r['policy'], np.float32); pol = np.where(pol < 0, 0, pol)  # illegal moves are -1
        mv = int(moves[t])  # row-major from top-left == our index
        p_main[t] = pol[mv]
        rank_main[t] = int((pol > pol[mv]).sum())
        ent_main[t] = ent(pol); top1_main[t] = pol.max()
        ri = r['rootInfo']; wr[t] = ri.get('rawWinrate', ri.get('winrate')); lead[t] = ri.get('rawLead', ri.get('scoreLead')); sstd[t] = ri.get('rawStScoreError', ri.get('scoreStdev', np.nan))
        for j, h in enumerate(humans):
            rh = h.get(t)
            if rh is not None and ('humanPolicy' in rh or 'policy' in rh):
                ph = np.asarray(rh.get('humanPolicy', rh.get('policy')), np.float32); ph = np.where(ph < 0, 0, ph)  # human model as -model => 'policy' is the human policy
                p_hum[t, j] = ph[mv]; ent_hum[t, j] = ent(ph); top1_hum[t, j] = ph.max(); rank_hum[t, j] = int((ph > ph[mv]).sum())
    return {'p_main': p_main, 'rank_main': rank_main, 'winrate': wr, 'lead': lead, 'p_human': p_hum,
            'ent_main': ent_main, 'top1_main': top1_main, 'score_std': sstd, 'ent_human': ent_hum, 'top1_human': top1_hum, 'rank_human': rank_hum}


def run_games(ex, items, out_dir, shard_size=500, window=48, tag='train'):
    """items: list of (key, moves ndarray, meta dict). Up to `window` games are in flight, results are consumed in order."""
    from collections import deque
    os.makedirs(out_dir, exist_ok=True)
    shard, shard_id, t0, n = [], len(glob.glob(os.path.join(out_dir, f'{tag}_*.pkl'))), time.time(), 0
    fly = deque(); i = 0
    while i < len(items) or fly:
        while i < len(items) and len(fly) < window:
            key, moves, meta = items[i]; i += 1
            hd = int(meta.get('hd', 0)); qm = sym_points(moves, ex.sym) if ex.sym else moves  # query frame; the features only use the played move's rank/prob
            fly.append((key, moves, meta, qm, ([] if ex.skip_main else [ex.submit(key, qm, None, hd)]) + [ex.submit(key, qm, p, hd) for p in ex.profiles]))
        key, moves, meta, qm, qs = fly.popleft()
        try:
            res = ex.collect(qs, timeout=600)
        except TimeoutError:
            print(f'timeout on game {key}, skipped', flush=True)
            with ex.lock:
                for q in qs: ex.pending.pop(q, None); ex.done.pop(q, None)
            continue
        if ex.skip_main:
            res = [res[0]] + res  # human-only pass: reuse first profile's responses for the (dummy) main fields
        if res[0] is None:
            continue
        main = res[0]['results']; humans = [r['results'] if r else {} for r in res[1:]]
        f = features_from_results(qm, main, humans); f.update(meta); f['key'] = key; f['moves'] = np.asarray(moves, np.int16)
        shard.append(f); n += 1
        if len(shard) >= shard_size:
            pickle.dump(shard, open(os.path.join(out_dir, f'{tag}_{shard_id:04d}.pkl'), 'wb')); shard_id += 1; shard = []
        if n % 32 == 0 or (i >= len(items) and not fly):
            el = time.time() - t0
            print(f'{n}/{len(items)} games  {n * 220 * (1 + len(ex.profiles)) / el:.0f} NN evals/s  {el / 60:.1f} min', flush=True)
    if shard:
        pickle.dump(shard, open(os.path.join(out_dir, f'{tag}_{shard_id:04d}.pkl'), 'wb'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games-per-player', type=int, default=6); ap.add_argument('--profiles', nargs='*', default=['rank_8k', 'rank_2k', 'rank_2d', 'rank_6d'])
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_proc', 'kata')); ap.add_argument('--test', nargs='*', default=[])
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--skip-done', action='store_true')
    ap.add_argument('--keys', default='', help='pickle/DataFrame with a key column: analyze exactly these packed game indices')
    ap.add_argument('--exclude-keys', nargs='*', default=[], help='pickle/DataFrame(s) with a key column: never sample these games')
    ap.add_argument('--only-val', action='store_true', help='only sample games of validation players (split.npz)'); ap.add_argument('--cfg', default='analysis.cfg', help='analysis config file name under katago/')
    ap.add_argument('--only-hd2', action='store_true', help='keep only handicap games (hd >= 2), e.g. to re-extract them with the stones placed')
    ap.add_argument('--main-model', default='kata1-b18c384nbt.bin.gz'); ap.add_argument('--skip-main', action='store_true', help='human-only pass (main-net fields are dummies)')
    ap.add_argument('--sym', type=int, default=0, help='rotate/reflect the board of every query (0..7); with nnRandomize=false this fixes the NN symmetry for all nets of a position')
    a = ap.parse_args()
    ex = Extractor(a.profiles, a.main_model, a.skip_main, a.cfg, a.sym)
    try:
        if a.test:
            import pandas as pd
            tdone = set()
            if a.skip_done:  # resume after an interruption: finished shards are kept, only the games of the unfinished shard are redone
                for f in glob.glob(os.path.join(a.out, '*.pkl')): tdone.update(d['key'] for d in pickle.load(open(f, 'rb')))
                print(f'{len(tdone)} test games already done', flush=True)
            for path in a.test:
                df = pd.read_csv(path); items = []
                for _, r in df.iterrows():
                    n = int(r['num_games'])
                    for k in range(1, n + 1):
                        s = r.get(f'sgf_{k}')
                        if isinstance(s, str) and s.strip():
                            if f"{r['question_id']}#{k}" in tdone: continue
                            items.append((f"{r['question_id']}#{k}", parse_moves(s), {'question_id': r['question_id'], 'k': k, 'color': r[f'color_{k}'], 'hd': parse_handicap(s)}))
                if a.limit: items = items[:a.limit]
                run_games(ex, items, a.out, tag=os.path.basename(path).replace('.csv', ''))
        else:
            from data import Packed
            pk = Packed(); rng = np.random.default_rng(a.seed)
            done = set()
            for ek in a.exclude_keys:
                import pandas as pd
                done.update(pd.read_pickle(ek)['key'].astype(int).tolist())
            if a.skip_done:
                for f in glob.glob(os.path.join(a.out, 'train_*.pkl')):
                    done.update(d['key'] for d in pickle.load(open(f, 'rb')))
            items = []
            if a.keys:
                import pandas as pd
                for g in pd.read_pickle(a.keys)['key'].astype(int).tolist():
                    if g in done: continue
                    items.append((g, pk.game(g)[0], {'label': int(pk.label[g]), 'player': int(pk.player[g]), 'color': int(pk.color[g]), 'hd': int(pk.hd[g])}))
            else:
              players = np.unique(pk.player)
              if a.only_val:
                players = np.load(os.path.join(ROOT, 'data_proc', 'split.npz'))['val_players']
              for p in players:
                gi = np.flatnonzero(pk.player == p)
                gi = rng.choice(gi, min(a.games_per_player, len(gi)), replace=False)
                for g in gi:
                    if int(g) in done: continue
                    items.append((int(g), pk.game(int(g))[0], {'label': int(pk.label[g]), 'player': int(p), 'color': int(pk.color[g]), 'hd': int(pk.hd[g])}))
            if a.only_hd2: items = [it for it in items if it[2]['hd'] >= 2]
            if a.limit: items = items[:a.limit]
            print(f'{len(items)} games to analyze, profiles {a.profiles}', flush=True)
            run_games(ex, items, a.out)
    finally:
        ex.close()


if __name__ == '__main__':
    main()
