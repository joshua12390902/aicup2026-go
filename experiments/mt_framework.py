"""Multi-task set model for rank prediction (research 2026-11-07, user's "Multi-Task & Hybrid Framework" request).
Input: a question = a set of per-game feature vectors [B, L, D] (the tokens of src/qset.py: stacker evidence of both sides + per-game
features), L = 5..20 with a mask. One backbone, three heads:
  C  10-class softmax (the proven head; metric-aware decision needs calibrated class probabilities),
  A  unit-norm embedding for supervised contrastive learning over PLAYERS (two views = two disjoint game subsets of one player),
  B  heteroscedastic regression on the rank index: mu and s = log sigma^2, Gaussian NLL, with an optional small-loss filter.
Prediction: class probabilities = (1 - w) softmax(C) + w * Gaussian-CDF bins of (mu, sigma). Everything else (natural prior, decide()) unchanged.
References (published): Ilse et al. 2018 (attention MIL pooling); Khosla et al. 2020 (SupCon); Nix & Weigend 1994 / Kendall & Gal 2017
(heteroscedastic NLL); Han et al. 2018 co-teaching, Jiang et al. 2018 MentorNet (small-loss selection); Saerens et al. 2002 / Lipton et al.
2018 (label shift EM / BBSE - formula only, NOT used: the team does not adapt to test statistics); Menon et al. 2021 (logit adjustment).
  python experiments/mt_framework.py        # forward / loss demo on random tensors
Hooked into experiments/qset_big.py with QLOSS=mt (same evaluation questions as production). The classes live in src/qset_mt.py since the
no-filter variant (QLOSS=mt0) became the production family qsetM / qsetMN (PLAN 2026-11-07 16:10); this file keeps the demo and logit_adjust."""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from qset_mt import AttentionPool, MTSet, supcon, gaussian_class_probs, MTLoss, mt_probs, predict_mt   # the production classes (src/qset_mt.py)


def logit_adjust(logp, prior_train, prior_cond):
    """Menon et al. 2021 style adjustment with a TRAINING-estimated conditional prior: log p(y | x, c) = log p(y | x) - log p_train(y) + log p_train(y | c),
    where c is an observable covariate of the question (e.g. the bin of the target-opponent gap d, the question size). All three terms come
    from training data only; nothing is estimated on the test set. logp [B, K] (log class probabilities), priors [K] / [B, K]."""
    return torch.log_softmax(logp - torch.log(prior_train)[None] + torch.log(prior_cond), -1)


# Label-shift EM (Saerens et al. 2002), formula only, deliberately NOT wired in: pi_{t+1}(k) = mean_i p_t(k | x_i), p_t(k | x_i) ∝ p(k | x_i) pi_t(k) / pi_train(k).
# The team's rule: no adaptation to test-set statistics (an EM estimate of the test prior was tried on 11/04-11/06 and was unstable, A -> 0).

if __name__ == '__main__':
    torch.manual_seed(0); B, L, D = 8, 20, 48; model = MTSet(D); crit = MTLoss(drop_frac=0.2, warmup=0)
    x = torch.randn(B, L, D); n = torch.randint(5, 21, (B,)); mask = torch.arange(L)[None] < n[:, None]; x = x * mask.unsqueeze(-1)
    y = torch.randint(0, 10, (B,)); pid = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])   # two views (disjoint game subsets) per player
    out = model(x, mask); loss, parts = crit(out, y, pid, step=1); loss.backward()
    print('logits', tuple(out['logits'].shape), 'z', tuple(out['z'].shape), 'mu', out['mu'][:3].tolist(), 'sigma', torch.exp(0.5 * out['logvar'][:3]).tolist())
    print('loss', round(loss.item(), 4), parts); p = mt_probs(out); print('probs sum', p.sum(1)[:2].tolist(), 'attention of question 0 (first n games):', out['att'][0, :int(n[0])].round(decimals=3).tolist()[:5], '...')
    print('logit-adjusted example:', logit_adjust(torch.log(p[:1]), torch.full((10,), .1), torch.tensor([[.3, .2, .1, .1, .05, .05, .05, .05, .05, .05]])).exp().round(decimals=3).tolist())
