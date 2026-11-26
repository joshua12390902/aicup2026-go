"""Multi-task question-level set model: the third set family of the production blend (PLAN 2026-11-07 16:10, experiments E10/E10b).
Same tokens as src/qset.py; one backbone (Transformer + gated attention pooling, Ilse et al. 2018) with three heads:
  C  10-class softmax,
  A  unit-norm embedding for supervised contrastive learning over players (Khosla et al. 2020): the two views of a player are two
     disjoint subsets of their games, drawn in the same training step,
  B  heteroscedastic regression on the rank index (Nix & Weigend 1994): mu and s = log sigma^2, Gaussian NLL.
Prediction: (1 - w) softmax(C) + w * Gaussian-CDF bins of (mu, sigma). The measured recipe (harness `QLOSS=mt0`): lam_a 0.3, lam_b 0.5,
w 0.3, NO small-loss filter (the filter was a negative item in the ablation). Trained by src/fit_qset.py --mt (out-prefix qsetM / qsetMN),
used by src/predict_stack.py --agg qset. experiments/mt_framework.py keeps the research entry point (demo, logit adjustment) on top of this."""
import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import NUM_CLASSES
from qset import pad


class AttentionPool(nn.Module):
    """Gated attention MIL pooling: alpha_i = softmax_i( w^T (tanh(V h_i) * sigmoid(U h_i)) ) over the valid games."""
    def __init__(s, d, da=64):
        super().__init__(); s.V = nn.Linear(d, da); s.U = nn.Linear(d, da); s.w = nn.Linear(da, 1)

    def forward(s, h, mask):
        a = s.w(torch.tanh(s.V(h)) * torch.sigmoid(s.U(h))).squeeze(-1).masked_fill(~mask, -1e9).softmax(1)   # [B, L]
        return (h * a.unsqueeze(-1)).sum(1), a


class MTSet(nn.Module):
    def __init__(s, d_in, d=96, layers=2, drop=.2, d_emb=64):
        super().__init__(); s.inp = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, drop, batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
        s.pool = AttentionPool(d); s.trunk = nn.Sequential(nn.Linear(3 * d + 2, 2 * d), nn.GELU(), nn.Dropout(drop))
        s.head_c = nn.Linear(2 * d, NUM_CLASSES)                       # C: 10-class logits
        s.head_a = nn.Sequential(nn.Linear(2 * d, d_emb))               # A: embedding -> unit sphere
        s.head_b = nn.Linear(2 * d, 2)                                  # B: (mu, log sigma^2) on the rank index 0..9

    def forward(s, x, mask):
        """x [B, L, d_in], mask [B, L] (True = a game). Returns dict(logits, z, mu, logvar, att)."""
        h = s.enc(s.inp(x), src_key_padding_mask=~mask); m = mask.unsqueeze(-1).float(); n = m.sum(1); mean = (h * m).sum(1) / n
        pooled, att = s.pool(h, mask); g = s.trunk(torch.cat([mean, pooled, mean * n / 10., torch.log(n), n / 20.], -1))
        mu_lv = s.head_b(g); return dict(logits=s.head_c(g), z=F.normalize(s.head_a(g), dim=-1), mu=mu_lv[:, 0], logvar=mu_lv[:, 1].clamp(-6, 4), att=att)


def supcon(z, pid, tau=0.1):
    """Supervised contrastive loss over a batch of unit vectors z [N, e] with player ids pid [N]:
    L = -1/N sum_i 1/|P(i)| sum_{p in P(i)} log( exp(z_i.z_p / tau) / sum_{a != i} exp(z_i.z_a / tau) ),  P(i) = same player, a != i."""
    sim = z @ z.t() / tau; N = len(z); eye = torch.eye(N, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9); logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    pos = (pid[:, None] == pid[None, :]) & ~eye; npos = pos.sum(1).clamp(min=1)
    return -((logp * pos).sum(1) / npos)[pos.any(1)].mean()


def gaussian_class_probs(mu, logvar):
    """P(k) = Phi((k + 0.5 - mu) / sigma) - Phi((k - 0.5 - mu) / sigma), k = 0..9, outer bins open-ended."""
    sigma = torch.exp(0.5 * logvar)[:, None]; b = torch.arange(NUM_CLASSES + 1, device=mu.device, dtype=mu.dtype)[None] - 0.5
    cdf = 0.5 * (1 + torch.erf((b - mu[:, None]) / (sigma * math.sqrt(2)))); cdf[:, 0] = 0; cdf[:, -1] = 1
    return (cdf[:, 1:] - cdf[:, :-1]).clamp(min=1e-6)


class MTLoss(nn.Module):
    """L = CE(logits, y) + lam_b * NLL_B + lam_a * SupCon.  NLL_B,i = 0.5 exp(-s_i)(y_i - mu_i)^2 + 0.5 s_i (s = log sigma^2).
    Optional small-loss filter (co-teaching style; drop_frac > 0): after `warmup` steps the `drop_frac` samples with the largest NLL_B get
    weight 0 in NLL_B (and, if filter_ce, in the CE term). Never touches the contrastive term. Production uses drop_frac = 0."""
    def __init__(s, lam_a=0.3, lam_b=0.5, drop_frac=0., warmup=0, filter_ce=False, tau=0.1):
        super().__init__(); s.lam_a, s.lam_b, s.drop_frac, s.warmup, s.filter_ce, s.tau = lam_a, lam_b, drop_frac, warmup, filter_ce, tau

    def forward(s, out, y, pid, step, soft=None):
        yf = y.float(); nll = 0.5 * torch.exp(-out['logvar']) * (yf - out['mu']) ** 2 + 0.5 * out['logvar']
        ce = F.cross_entropy(out['logits'], y, reduction='none'); w = torch.ones_like(nll)
        if soft is not None:   # soft targets [B, K] (research 2026-11-11, experiments/qset_big.py SDM): soft cross-entropy and the expected Gaussian NLL under the soft target; default None = unchanged
            k = torch.arange(soft.shape[1], device=soft.device, dtype=soft.dtype); ce = -(soft * torch.log_softmax(out['logits'].float(), 1)).sum(1)
            nll = 0.5 * torch.exp(-out['logvar']) * (soft * (k[None] - out['mu'][:, None]) ** 2).sum(1) + 0.5 * out['logvar']
        if s.drop_frac > 0 and step > s.warmup:
            k = int(len(nll) * (1 - s.drop_frac)); keep = torch.topk(nll.detach(), k, largest=False).indices; w = torch.zeros_like(nll); w[keep] = 1.
        wce = w if s.filter_ce else torch.ones_like(w)
        la = supcon(out['z'], pid, s.tau) if s.lam_a > 0 else nll.new_zeros(())
        return (wce * ce).sum() / wce.sum() + s.lam_b * (w * nll).sum() / w.sum().clamp(min=1) + s.lam_a * la, dict(ce=ce.mean().item(), nll=nll.mean().item(), con=float(la.detach()), kept=float(w.mean()))


@torch.no_grad()
def mt_probs(out, w_gauss=0.3):
    """Class probabilities for decide(): mixture of the softmax head and the Gaussian bins of head B."""
    return (1 - w_gauss) * out['logits'].float().softmax(-1) + w_gauss * gaussian_class_probs(out['mu'].float(), out['logvar'].float())


@torch.no_grad()
def predict_mt(models, Xt, qs, w_gauss=0.3, bs=2048):
    """Mean class probabilities of the MT models for the questions qs (same interface as qset.predict)."""
    out = np.zeros((len(qs), NUM_CLASSES))
    for m in models:
        m.eval()
        for k in range(0, len(qs), bs): x, mk = pad(Xt, qs[k:k + bs]); out[k:k + bs] += mt_probs(m(x, mk), w_gauss).cpu().numpy() / len(models)
    return out
