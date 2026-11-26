"""KataGo human-SL network (b18c384nbt-humanv0, KataGo Neural Network License, https://katagotraining.org/network_license/) as a PyTorch module,
built with KataGo's own training code (external/katago_src/python, MIT). The raw checkpoint is read with the whitelist unpickler of se_net.py
(tensors, dicts, numbers only; the checkpoint's running-metric defaultdicts become plain dicts), never with torch.load(weights_only=False).
Metadata rows follow KataGo's rank profiles (cpp/neuralnet/sgfmetadata.cpp makeBasicRankProfile): KGS source, byo-yomi 20 min + 5x30 s, date 2020-03-01;
inverse rank 1 = 9d ... 9 = 1d, 10 = 1k ... 29 = 20k."""
import collections, datetime, os, pickle, sys, zipfile
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'external', 'katago_src', 'python'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from se_net import _Reader
from katago.game.board import Board
from katago.game.sgfmetadata import SGFMetadata
from katago.train.model_pytorch import Model
from katago.train.load_model import load_model_state_dict
CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'external', 'katago_human', 'b18c384nbt-humanv0.ckpt')
RULES = {"koRule": "KO_SIMPLE", "scoringRule": "SCORING_AREA", "taxRule": "TAX_NONE", "multiStoneSuicideLegal": False, "hasButton": False, "encorePhase": 0, "passWouldEndPhase": False, "whiteKomi": 7.5, "asymPowersOfTwo": 0.0}
INV_RANK = {**{f'{d}d': 10 - d for d in range(1, 10)}, **{f'{k}k': 9 + k for k in range(1, 21)}}


class _CkptReader(_Reader):
    def find_class(self, mod, name):
        if (mod, name) == ('collections', 'defaultdict'): return lambda *a: {}  # running metrics: a plain dict is enough
        if mod in ('builtins', '__builtin__') and name in ('float', 'int', 'str', 'bool', 'set', 'frozenset'): return {'float': float, 'int': int, 'str': str, 'bool': bool, 'set': set, 'frozenset': frozenset}[name]  # plain data types only
        if (mod, name) == ('torch._utils', '_rebuild_parameter'): return lambda t, *a: t
        return super().find_class(mod, name)


def read_ckpt(path=CKPT):
    z = zipfile.ZipFile(path); name = next(n for n in z.namelist() if n.endswith('/data.pkl')); prefix = name[:-len('data.pkl')]
    with z.open(name) as f: return _CkptReader(f, z, prefix).load()


def build(device='cuda', ckpt=CKPT):
    """The human-SL Model in eval mode on device, and its config."""
    sd = read_ckpt(ckpt); cfg = sd['config']; m = Model(cfg, 19); m.initialize()
    m.load_state_dict(load_model_state_dict(sd)); m.to(device).eval(); return m, cfg


def meta_row(inverse_rank=None, next_player=Board.BLACK, opp_inverse_rank=None):
    """KataGo's rank profile for the player to move; inverse_rank None = rank unknown. Same rank for both sides unless opp_inverse_rank is given."""
    md = SGFMetadata(); md.bIsHuman = md.wIsHuman = True; md.gameRatednessIsUnknown = True; md.tcIsUnknown = False; md.tcIsByoYomi = True
    md.mainTimeSeconds = 1200; md.periodTimeSeconds = 30; md.byoYomiPeriods = 5; md.gameDate = datetime.date(2020, 3, 1); md.source = SGFMetadata.SOURCE_KGS
    pla, opp = inverse_rank, (inverse_rank if opp_inverse_rank is None else opp_inverse_rank)
    b, w = (pla, opp) if next_player == Board.BLACK else (opp, pla)
    if b is None: md.bRankIsUnknown = True
    else: md.inverseBRank = int(b)
    if w is None: md.wRankIsUnknown = True
    else: md.inverseWRank = int(w)
    return md.get_metadata_row(next_player, 361).astype(np.float32)
