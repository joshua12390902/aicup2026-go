"""Out-of-fold predictions of an existing stacker with OTHER cnn_ logits (e.g. computed from every move instead of 48): what the test-day
pipeline actually does when the stacker was trained on capped logits. Each fold's model predicts its own held-out games, same key order as oof.npz.
  python experiments/oof_alt.py runs/cv_AB_v5 --table data_proc/kata_gamesA.pkl ... --cnn data_proc/cnn_logits_v5all_A.npz ... --out oof_v5all.npz"""
import sys, os, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from stack import load_table
ap = argparse.ArgumentParser(); ap.add_argument('cv'); ap.add_argument('--table', nargs='+', required=True); ap.add_argument('--cnn', nargs='+', required=True); ap.add_argument('--out', default='oof_v5all.npz'); a = ap.parse_args()
meta = json.load(open(os.path.join(a.cv, 'meta.json'))); z = np.load(os.path.join(a.cv, 'oof.npz')); feats = meta['features']
df = load_table(a.cnn, a.table).reset_index(drop=True); df = df.set_index('key').loc[z['key']].reset_index(); assert len(df) == len(z['key'])
X = df[feats].values.astype(np.float32); fold = z['fold']; P = np.zeros((len(X), z['probs'].shape[1]))
for f in range(int(fold.max()) + 1):
    m = fold == f; models = sorted(g for g in os.listdir(a.cv) if g.startswith(f'model_f{f}_s') and g.endswith('.txt'))
    P[m] = np.mean([lgb.Booster(model_file=os.path.join(a.cv, g)).predict(X[m]) for g in models], 0)
y = z['label'].astype(int); print(f'{a.cv}: acc with original logits {(z["probs"].argmax(1) == y).mean():.4f} -> with {os.path.basename(a.cnn[0])} {(P.argmax(1) == y).mean():.4f}', flush=True)
np.savez(os.path.join(a.cv, a.out), key=z['key'], probs=P, label=z['label'], player=z['player'], fold=z['fold'])
