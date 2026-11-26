"""Parse the 10 training CSVs into packed numpy arrays under data_proc/.
Handicap games (dataset v1.1 tag HD[n]) get their stones placed and colours un-flipped in the capture replay;
games.npz stores hd per game and the loaders derive setup/first from it.
Usage: python src/parse_sgf.py [--nproc 22] [--raw data_raw/v11/training --out data_proc/v11]"""
import argparse, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from common import LEVELS, parse_moves, replay_captures, parse_handicap, setup_first

RAW = os.path.join(os.path.dirname(__file__), '..', 'data_raw', 'training')
OUT = os.path.join(os.path.dirname(__file__), '..', 'data_proc')


def work(sgfs):
    mv_list, cm_list, cp_list, nmv, ncap, hds = [], [], [], [], [], []
    for s in sgfs:
        m = parse_moves(s); hd = parse_handicap(s); setup, first = setup_first(hd)
        caps = replay_captures(m, setup, first)
        mv_list.append(m); nmv.append(len(m)); hds.append(hd)
        if caps:
            cm, cp = zip(*caps)
        else:
            cm, cp = (), ()
        cm_list.append(np.asarray(cm, dtype=np.int16)); cp_list.append(np.asarray(cp, dtype=np.uint16)); ncap.append(len(cm))
    return (np.concatenate(mv_list) if mv_list else np.zeros(0, np.uint16), np.asarray(nmv, np.int16),
            np.concatenate(cm_list) if cm_list else np.zeros(0, np.int16),
            np.concatenate(cp_list) if cp_list else np.zeros(0, np.uint16), np.asarray(ncap, np.int32), np.asarray(hds, np.int8))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--nproc', type=int, default=22); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--raw', default=RAW); ap.add_argument('--out', default=OUT)
    a = ap.parse_args(); RAWD, OUTD = a.raw, a.out
    os.makedirs(OUTD, exist_ok=True)
    labels, players, colors, rows, levels_idx, hd_parts = [], [], [], [], [], []
    moves_parts, nmv_parts, cm_parts, cp_parts, ncap_parts = [], [], [], [], []
    t0 = time.time()
    with Pool(a.nproc) as pool:
        for li, lv in enumerate(LEVELS):
            df = pd.read_csv(os.path.join(RAWD, f'train_{lv}.csv'))
            if a.limit: df = df.iloc[:a.limit]
            assert (df['rank'] == lv).all()
            labels.append(np.full(len(df), li, np.int8))
            players.extend(df['player_id'].tolist())
            colors.append((df['color'].values == 'W').astype(np.int8))
            rows.append(np.arange(len(df), dtype=np.int32)); levels_idx.append(np.full(len(df), li, np.int8))
            sg = df['sgf_content'].tolist(); CH = 1000
            chunks = [sg[i:i + CH] for i in range(0, len(sg), CH)]
            for mv, nm, cm, cp, nc, hd in pool.imap(work, chunks):
                moves_parts.append(mv); nmv_parts.append(nm); cm_parts.append(cm); cp_parts.append(cp); ncap_parts.append(nc); hd_parts.append(hd)
            print(f'{lv}: {len(df)} games  {time.time()-t0:.0f}s', flush=True)
    label = np.concatenate(labels); color = np.concatenate(colors)
    n_moves = np.concatenate(nmv_parts); ncap = np.concatenate(ncap_parts)
    moves = np.concatenate(moves_parts); cap_move = np.concatenate(cm_parts); cap_pt = np.concatenate(cp_parts)
    move_ptr = np.zeros(len(label) + 1, np.int64); move_ptr[1:] = np.cumsum(n_moves)
    cap_ptr = np.zeros(len(label) + 1, np.int64); cap_ptr[1:] = np.cumsum(ncap)
    uniq = {p: i for i, p in enumerate(dict.fromkeys(players))}
    player = np.asarray([uniq[p] for p in players], np.int32)
    hd = np.concatenate(hd_parts)
    np.savez(os.path.join(OUTD, 'games.npz'), label=label, player=player, color=color, n_moves=n_moves,
             move_ptr=move_ptr, cap_ptr=cap_ptr, level=np.concatenate(levels_idx), row=np.concatenate(rows), hd=hd)
    np.save(os.path.join(OUTD, 'moves.npy'), moves); np.save(os.path.join(OUTD, 'cap_move.npy'), cap_move); np.save(os.path.join(OUTD, 'cap_pt.npy'), cap_pt)
    pd.DataFrame({'player_id': list(uniq.keys()), 'pid': list(uniq.values())}).to_csv(os.path.join(OUTD, 'players.csv'), index=False)
    print(f'done: {len(label)} games, {len(moves)} moves, {len(cap_pt)} captured stones, {len(uniq)} players, handicap counts {np.bincount(hd, minlength=10).tolist()}, {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
