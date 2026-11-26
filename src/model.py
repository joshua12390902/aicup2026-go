import torch, torch.nn as nn, torch.nn.functional as F
from common import NUM_PLANES, NUM_CLASSES


class Block(nn.Module):
    def __init__(self, c, drop_path=0.0):
        super().__init__()
        self.dp = drop_path
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.b2 = nn.BatchNorm2d(c)
        self.se = nn.Sequential(nn.Linear(c, c // 4), nn.ReLU(inplace=True), nn.Linear(c // 4, c), nn.Sigmoid())
        nn.init.zeros_(self.b2.weight)  # zero-init residual branch for stable deep training

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)), inplace=True)
        h = self.b2(self.c2(h))
        s = self.se(h.mean((2, 3)))[:, :, None, None]
        if self.training and self.dp > 0:  # stochastic depth: drop the whole residual branch per sample
            keep = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) >= self.dp).to(h.dtype) / (1 - self.dp)
            h = h * keep
        return F.relu(x + h * s, inplace=True)


class RankNet(nn.Module):
    """Per-position rank logits. Input [B,14,19,19] -> [B,10] plus a 64-d embedding."""
    def __init__(self, ch=128, blocks=10, in_planes=NUM_PLANES, n_cls=NUM_CLASSES, drop_path=0.0, head='flat'):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_planes, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        self.body = nn.Sequential(*[Block(ch, drop_path * i / max(1, blocks - 1)) for i in range(blocks)])
        self.head = head
        if head == 'flat':  # original: 1x1 conv to 8 planes, flattened (2,888) + global mean (ch) -> MLP
            self.head_conv = nn.Sequential(nn.Conv2d(ch, 8, 1, bias=False), nn.BatchNorm2d(8), nn.ReLU(inplace=True))
            self.fc = nn.Sequential(nn.Linear(8 * 361 + ch, 256), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(256, n_cls)); fin = 8 * 361 + ch
        else:  # pooled: global mean + global max + trunk feature at the move just played -> LayerNorm -> MLP (no dropout)
            self.norm = nn.LayerNorm(3 * ch)
            self.fc = nn.Sequential(nn.Linear(3 * ch, 256), nn.SiLU(), nn.Linear(256, n_cls)); fin = 3 * ch
        scale = torch.ones(1, in_planes, 1, 1); scale[0, 13] = 1 / 255  # progress plane is stored as 0..255
        self.register_buffer('in_scale', scale)
        self.policy = nn.Conv2d(ch, 1, 1)  # auxiliary next-move head (361 logits), only used in training when --policy-w > 0
        self.beta = nn.Sequential(nn.Linear(fin, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))  # scalar strength score per position (Bradley-Terry head, --bt-w > 0), as Chen et al. 2025

    def forward_aux(self, x):
        f, h = self.features(x)
        return self.fc(f), self.policy(h).flatten(1)

    def forward_all(self, x):
        """rank logits [P,C], next-move logits [P,361], strength beta [P]"""
        f, h = self.features(x)
        return self.fc(f), self.policy(h).flatten(1), self.beta(f).squeeze(1)

    def features(self, x):
        h = self.body(self.stem(x * self.in_scale))
        if self.head == 'flat':
            return torch.cat([self.head_conv(h).flatten(1), h.mean((2, 3))], 1), h
        B = h.shape[0]
        loc = x[:, 3].flatten(1).argmax(1)  # plane 3 = the move just played
        at = h.flatten(2)[torch.arange(B, device=x.device), :, loc]
        return F.silu(self.norm(torch.cat([h.mean((2, 3)), h.amax((2, 3)), at], 1))), h

    def forward(self, x):
        return self.fc(self.features(x)[0])


def load_weights(net, state):
    """Load a checkpoint; checkpoints saved before the auxiliary policy head existed may lack policy.* (unused at inference)."""
    missing, unexpected = net.load_state_dict(state, strict=False)
    assert not unexpected and all(k.startswith(('policy.', 'beta.')) for k in missing), (missing, unexpected)
    return net


def bag_logits(logits, ptr):
    """Mean of per-position logits within each bag. logits [P,C], ptr [B+1] -> [B,C]"""
    out = []
    for i in range(len(ptr) - 1):
        out.append(logits[ptr[i]:ptr[i + 1]].mean(0))
    return torch.stack(out)
