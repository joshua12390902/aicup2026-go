"""How fast does KataGo's own python feature builder (external/katago_src/python, MIT) produce the 22 binary + 19 global input features? One test game, one process."""
import sys, time, re, numpy as np, pandas as pd
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'external/katago_src/python'))
from katago.game.board import Board
from katago.game.gamestate import GameState
from katago.game.features import Features
from katago.train import modelconfigs
cfg = modelconfigs.config_of_name['b18c384nbt'] if hasattr(modelconfigs, 'config_of_name') else modelconfigs.b18c384nbt
feat = Features(cfg, 19); print('bin', feat.bin_input_shape, 'global', feat.global_input_shape, 'version', feat.version)
d = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests/rank_prediction_test_public.csv'), nrows=2)
sgf = d.loc[0, 'sgf_1']; mv = re.findall(r';([BW])\[([a-s]{0,2})\]', sgf); print(len(mv), 'moves, HD', re.findall(r'HD\[(\d+)\]', sgf))
rules = {"koRule": "KO_SIMPLE", "scoringRule": "SCORING_AREA", "taxRule": "TAX_NONE", "multiStoneSuicideLegal": False, "hasButton": False, "encorePhase": 0, "passWouldEndPhase": False, "whiteKomi": 7.5, "asymPowersOfTwo": 0.0}
gs = GameState(19, rules); t0 = time.time(); n = 0
for c, p in mv:
    pla = Board.BLACK if c == 'B' else Board.WHITE
    loc = Board.PASS_LOC if p == '' else gs.board.loc(ord(p[0]) - 97, ord(p[1]) - 97)
    b, g = gs.get_input_features(feat); n += 1
    gs.play(pla, loc)
dt = time.time() - t0; print(f'{n} positions in {dt:.2f}s = {n/dt:.0f} pos/s per process; nonzero bin planes', int((b[0].reshape(b.shape[1], -1).sum(1) > 0).sum()), 'global', np.round(g[0][:10], 2).tolist())
