"""Checks of the role-matched rank profiles of experiments/oid_stack.py (OID_PROFILE_ROLE=1; 2026-11-16). CPU only, no fit (OID_DUMP stops before the LightGBM).
  python -I experiments/diag_1116/role_profile_checks.py OIDFILE [WORKDIR] [REFNPZ]          env OID_STACK=<path of the script under test> (default experiments/oid_stack.py)
(1) switch off: the feature matrix (training and test rows) and the cache fingerprint are bit-identical to those of the script BEFORE the role-matched profiles
    (git show b91d5c1~1:experiments/oid_stack.py, with a dump inserted before the fit); and with the role switch on and the global generic matrix (debug option
    OID_PROFILE_MGF=0) the 12 + 11 shared columns are unchanged;
(2) leak test: the labels of the players of player fold 0 are REPLACED by random labels (OID_PERM=0; a redraw, so that paths through label counts show as well as
    paths through individual labels). Rows of fold-0 players whose five candidates are all outside fold 0 must not change in any profile column (per-fold
    generic matrix: exactly 0). Rows with a fold-0 candidate change through that candidate's own label (allowed: the storing player is never among the
    candidates, and on the test every candidate's label is known); rows of the other folds change (they may use fold-0 labels); the test rows change (they
    average the five fold versions). Also for OID_PROFILE_MGF=1 without the role columns (the clean reference arm);
(3) optional, REFNPZ = output of research/research_notes/2026-11-16_design_downstream_v3/rating_prof2.py OIDFILE REFNPZ: with the global generic matrix the 12 new
    columns reproduce the design pilot's 'pcond' set.
Results of 2026-11-16 on oid_t25nb.npz: (1) identical; (2) 65,318 rows, max |diff| 0.0 (old 11 and new 12 columns; with the global matrix the old columns move by
0.1 and the new ones by 0.6); (3) max |diff| 0.0. An independent review (research/research_notes/2026-11-16_review_role_profiles/) repeated (1)-(3) with its own
perturbations (single players, every fold, label sources and candidate labels separated) and compared the columns with a loop-based reference implementation."""
import os, subprocess, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); f = sys.argv[1]; W = sys.argv[2] if len(sys.argv) > 2 else os.path.join(R, 'data_proc', 'exp', 'diag_role'); REF = sys.argv[3] if len(sys.argv) > 3 else ''; os.makedirs(W, exist_ok=True); os.chdir(R)
SCRIPT = os.environ.get('OID_STACK', 'experiments/oid_stack.py')
def dump(name, script=SCRIPT, **env):
    out = f'{W}/dump_{name}.npz'; e = {**os.environ, 'OID_PROFILE': '1', 'OMP_NUM_THREADS': '2', 'OID_DUMP': out, **env}
    if os.path.exists(out): os.remove(out)
    r = subprocess.run([sys.executable, '-I', script, f, 'zzdump', 'D2', '0'], env=e, capture_output=True, text=True); assert os.path.exists(out), r.stdout[-2000:] + r.stderr[-2000:]; return np.load(out)
old = subprocess.run(['git', 'show', 'b91d5c1~1:experiments/oid_stack.py'], capture_output=True, text=True, check=True).stdout; a_ = 'SIG = np.array('; assert old.count(a_) == 1; b_ = old.index(a_); e_ = old.index('\n', b_)
open(f'{W}/oid_stack_before.py', 'w').write(old[:e_ + 1] + "np.savez(os.environ['OID_DUMP'], X=X, XT=np.stack(XPT), SIG=SIG); sys.exit(0)\n" + old[e_ + 1:])   # the previous script, stopped after its fingerprint
d_old = dump('old', script=f'{W}/oid_stack_before.py'); d0 = dump('0'); g = dump('g', OID_PROFILE_ROLE='1', OID_PROFILE_MGF='0'); fm = dump('f', OID_PROFILE_ROLE='1'); fp = dump('fp', OID_PROFILE_ROLE='1', OID_PERM='0'); gp = dump('gp', OID_PROFILE_ROLE='1', OID_PROFILE_MGF='0', OID_PERM='0')
m0 = dump('m', OID_PROFILE_MGF='1'); mp = dump('mp', OID_PROFILE_MGF='1', OID_PERM='0')
print(f'(1) switch off {d0["X"].shape} against the script before the change: training features identical {bool((d0["X"] == d_old["X"]).all())}, test features {bool((d0["XT"] == d_old["XT"]).all())}, fingerprint {bool(len(d0["SIG"]) == len(d_old["SIG"]) and (d0["SIG"] == d_old["SIG"]).all())}')
print(f'    role on {g["X"].shape}, global generic matrix: shared columns identical {bool((g["X"][:, :23] == d0["X"][:, :23]).all() and (g["X"][:, -2:] == d0["X"][:, -2:]).all())}; test features {bool((g["XT"][..., :11] == d0["XT"]).all())} | per-fold matrix without the role columns {m0["X"].shape}: old 11 columns equal those of the role run {bool((m0["X"][:, 12:23] == fm["X"][:, 12:23]).all())}; fingerprints (off / per-fold / role) {len(d0["SIG"])} / {len(m0["SIG"])} / {len(fm["SIG"])} values')
o = np.load(f); zf = np.load('runs/cv_ABD2d0_v5/oof.npz'); NPL = len(o['plab']); pf = np.full(NPL, -1); pf[zf['player']] = zf['fold']; fold = fm['fold']; c0 = (pf[fm['topi']] == 0).any(1); r0 = fold == 0
for name, a, b, hi in (('role columns, per-fold generic matrix (the shipped setting)', fm, fp, 35), ('per-fold generic matrix without the role columns', m0, mp, 23), ('role columns, global generic matrix (debug)', g, gp, 35)):
    d = np.abs(a['X'][:, 12:hi] - b['X'][:, 12:hi]); print(f'(2) fold-0 labels redrawn, {name}: {int((r0 & ~c0).sum())} fold-0 rows without a fold-0 candidate: max |diff| old 11 columns {d[r0 & ~c0][:, :11].max():.2e}' + (f', new 12 columns {d[r0 & ~c0][:, 11:].max():.2e}' if hi == 35 else '') + f' | {int((r0 & c0).sum())} fold-0 rows with a fold-0 candidate: {d[r0 & c0].max():.3f} | other folds {d[~r0 & (fold >= 0)].max():.3f} | test {np.abs(a["XT"] - b["XT"]).max():.3f}')
print(f'    new columns: NaN {int(np.isnan(fm["X"]).sum())}; mixture row sums {fm["X"][fold >= 0][:, 23:33].sum(1).min():.6f} .. {fm["X"][fold >= 0][:, 23:33].sum(1).max():.6f}; per-fold against global matrix: old columns max |diff| {np.abs(fm["X"][:, 12:23] - g["X"][:, 12:23]).max():.4f}, new {np.abs(fm["X"][:, 23:35] - g["X"][:, 23:35]).max():.4f}')
if REF:
    z = np.load(REF); assert (z['rows'] == g['idx']).all(); ref = np.c_[z['pcond_MIX'], z['pcond_MU'], z['pcond_SDV']]; print(f'(3) design pilot (pcond) reproduced with the global generic matrix: max |diff| {np.abs(g["X"][:, 23:35] - ref).max():.2e}')
