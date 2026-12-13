"""Exp. 46 shared code: Brooks-Iyengar fusion, MoNIG trained end-to-end with the published objective, progress."""
import ast
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
OFFICIAL = HERE / "third_party" / "MoNIG_official"
OFFICIAL_COMMIT = "2be09edc0893e97e80eb6a6db18c2f70977b1734"

def claude_progress(*args):
    """Progress-bar hook used during the original runs; a no-op in the public release."""


def official_functions():
    """moe_nig and criterion_nig, taken verbatim from the official src/utils.py (the module itself imports the
    multimodal dataset code, so only these two function definitions are compiled)."""
    src = (OFFICIAL / "src" / "utils.py").read_text(encoding="utf8")
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("moe_nig", "criterion_nig")]
    assert len(keep) == 2, "official MoNIG functions not found; clone github.com/MaHuanAAA/MoNIG into third_party/MoNIG_official"
    ns = {"torch": torch, "np": np}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(OFFICIAL / "src" / "utils.py"), "exec"), ns)
    official = ns["criterion_nig"]

    def criterion_fast(u, la, alpha, beta, y, hyp):
        """The official criterion_nig sums over the batch with Python's sum(), one autograd node per row. Called on
        1 x B row vectors it returns the B per-row losses (its division is then by 1), whose mean is the same
        quantity; `criterion_check` verifies the identity."""
        return official(u[None], la[None], alpha[None], beta[None], y[None], hyp).mean()

    return ns["moe_nig"], criterion_fast, official


class _Hyp:
    risk = 0.01  # official default (--risk)


def criterion_check(n=64, seed=0):
    """Largest relative difference between the official loss and its vectorised call on random inputs."""
    _, fast, official = official_functions()
    g = torch.Generator().manual_seed(seed)
    u, y = torch.randn(n, generator=g), torch.randn(n, generator=g)
    la, be = torch.rand(n, generator=g) + 0.1, torch.rand(n, generator=g) + 0.1
    al = torch.rand(n, generator=g) + 1.1
    a, b = float(official(u, la, al, be, y, _Hyp())), float(fast(u, la, al, be, y, _Hyp()))
    return abs(a - b) / abs(a)


class MoNIGFull(nn.Module):
    """One encoder per source, plus the pseudo-modality of the official CombModel (a second set of encoders whose
    hidden states are concatenated). Output parametrisation as in the official `split`."""

    def __init__(self, dims, h=64):
        super().__init__()
        enc = lambda d: nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())  # noqa: E731
        self.enc = nn.ModuleList([enc(d) for d in dims])
        self.head = nn.ModuleList([nn.Linear(h, 4) for _ in dims])
        self.enc2 = nn.ModuleList([enc(d) for d in dims])
        self.proj = nn.Sequential(nn.Linear(h * len(dims), h), nn.ReLU(), nn.Linear(h, h))
        self.head_c = nn.Linear(h, 4)

    @staticmethod
    def split(o):
        return o[:, 0], Fn.softplus(o[:, 1]), Fn.softplus(o[:, 2]) + 1, Fn.softplus(o[:, 3])

    def forward(self, Xs):
        outs = [self.split(hd(e(x))) for e, hd, x in zip(self.enc, self.head, Xs)]
        c = self.split(self.head_c(self.proj(torch.cat([e(x) for e, x in zip(self.enc2, Xs)], 1))))
        return outs, c


def fuse_full(moe_nig, outs, c):
    s = outs[0]
    for o in outs[1:]:
        s = moe_nig(*s, *o)
    return moe_nig(*s, *c)


def train_monig_full(Xtr, ytr, Xva, yva, seed, epochs=40, batch=32, lr=1e-3, clip=0.8, tag=None):
    moe_nig, criterion_nig, _ = official_functions()
    torch.manual_seed(seed)
    m = MoNIGFull([X.shape[1] for X in Xtr])
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=20, factor=0.1)
    Xt = [torch.tensor(X, dtype=torch.float32) for X in Xtr]
    Y = torch.tensor(ytr, dtype=torch.float32)
    Xv = [torch.tensor(X, dtype=torch.float32) for X in Xva]
    Yv = torch.tensor(yva, dtype=torch.float32)
    best, best_state = float("inf"), None
    hyp = _Hyp()
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(Y))
        for i in range(0, len(Y), batch):
            idx = perm[i:i + batch]
            if len(idx) < 2:
                continue
            outs, c = m([x[idx] for x in Xt])
            f = fuse_full(moe_nig, outs, c)
            loss = sum(criterion_nig(*o, Y[idx], hyp) for o in outs) + criterion_nig(*c, Y[idx], hyp) + criterion_nig(*f, Y[idx], hyp)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), clip)
            opt.step()
        m.eval()
        with torch.no_grad():
            outs, c = m(Xv)
            val = float(torch.mean(torch.abs(fuse_full(moe_nig, outs, c)[0] - Yv)))
        sched.step(val)
        if val < best:
            best, best_state = val, {k: v.clone() for k, v in m.state_dict().items()}
        if tag:
            claude_progress("-n", tag[0], tag[1] + f" epoch {ep + 1}/{epochs}")
    m.load_state_dict(best_state)
    m.eval()
    return m, best


def predict_monig_full(m, Xs):
    """Fused prediction and per-source/pseudo-modality outputs (arrays (n, K+1); last column = pseudo-modality)."""
    moe_nig, _, _ = official_functions()
    with torch.no_grad():
        outs, c = m([torch.tensor(X, dtype=torch.float32) for X in Xs])
        f = fuse_full(moe_nig, outs, c)
    P = [torch.stack([o[i] for o in outs] + [c[i]], 1).numpy().astype(float) for i in range(4)]
    return f[0].numpy().astype(float), P


def brooks_iyengar(G, h):
    """Brooks-Iyengar fusion of the intervals G[i, k] +/- h[k] (see README). Rows of G; h per source."""
    n, K = G.shape
    f = int(np.ceil(K / 2)) - 1
    need = K - f
    out = np.empty(n)
    lo, hi = G - h[None, :], G + h[None, :]
    for i in range(n):
        pts = np.concatenate([lo[i], hi[i]])
        typ = np.concatenate([np.ones(K), -np.ones(K)])
        order = np.lexsort((-typ, pts))  # at ties, openings first
        pts, typ = pts[order], typ[order]
        cov = np.cumsum(typ)[:-1]  # coverage on [pts[j], pts[j+1]]
        thr = need if cov.max() >= need else cov.max()
        sel = cov >= thr
        mid = 0.5 * (pts[:-1] + pts[1:])[sel]
        out[i] = float((mid * cov[sel]).sum() / cov[sel].sum())
    return out


def huber_rows(G, keep):
    out = np.empty(len(G))
    for i in range(len(G)):
        g = G[i, keep[i]]
        mu = np.median(g)
        s = 1.4826 * np.median(np.abs(g - mu)) + 1e-9
        for _ in range(50):
            w = np.minimum(1.0, 1.345 / np.maximum(np.abs((g - mu) / s), 1e-12))
            mu = (w * g).sum() / w.sum()
        out[i] = mu
    return out
