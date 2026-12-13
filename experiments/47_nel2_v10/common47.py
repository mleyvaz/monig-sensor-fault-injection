"""Exp. 47 shared code: RELIABLE-BA (official class and loss, loaded from the MIT-licensed checkout), metrics, bootstrap.
See README.md (plan committed before this file was written)."""
import sys
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E46 = ROOT / "experiments/46_nel2_v9_review_reanalysis"
RBA = HERE / "third_party" / "RELIABLE-BA"
RBA_COMMIT = "fec924ff7c9fd439415ff0c8baa8a3bda34d240b"
sys.path.insert(0, str(E46))
from common import claude_progress  # noqa: E402,F401


def _rba_modules():
    assert (RBA / "src" / "drug_models_emb.py").exists(), "clone github.com/yongchand/RELIABLE-BA into third_party/RELIABLE-BA"
    sys.path.insert(0, str(RBA))
    from src.drug_models_emb import DrugDiscoveryMoNIGEmb  # official model class
    from src.utils import criterion_nig, moe_nig  # official loss and aggregation
    return DrugDiscoveryMoNIGEmb, criterion_nig, moe_nig


def rba_aggregate(moe_nig, nigs):
    """Official `aggregate_nigs` (src/inference_drug_discovery.py): sequential moe_nig over the experts."""
    m = nigs[0]
    for o in nigs[1:]:
        m = moe_nig(*m, *o)
    return m


def rba_loss(criterion_nig, nigs, agg, y, risk):
    """Official training loss: sum of criterion_nig over the experts and the aggregate. The official criterion sums with
    Python's sum() over the batch (one autograd node per row); called on 1 x B row vectors it returns the B per-row
    losses, whose mean is the same quantity (checked in rba_check)."""
    hyp = types.SimpleNamespace(risk=risk)
    f = lambda u, la, al, be: criterion_nig(u.T, la.T, al.T, be.T, y[None], hyp).mean()  # noqa: E731
    return sum(f(*n) for n in nigs) + f(*agg)


def rba_check(n=64, seed=0):
    _, crit, _ = _rba_modules()
    g = torch.Generator().manual_seed(seed)
    u, y = torch.randn(n, 1, generator=g), torch.randn(n, generator=g)
    la, be = torch.rand(n, 1, generator=g) + .1, torch.rand(n, 1, generator=g) + .1
    al = torch.rand(n, 1, generator=g) + 1.1
    hyp = types.SimpleNamespace(risk=0.005)
    a = float(crit(u, la, al, be, y[:, None], hyp))
    hyp2 = types.SimpleNamespace(risk=0.005)
    b = float(crit(u.T, la.T, al.T, be.T, y[None], hyp2).mean())
    return abs(a - b) / abs(a)


def train_rba(Str, Ctr, ytr, Sva, Cva, yva, seed, epochs=150, batch=64, lr=5e-4, wd=1e-5, risk=0.005, clip=1.0,
              patience=30, tag=None):
    """Official defaults of src/train_drug_discovery_emb.py. S: expert scores (n, K); C: context (n, d), standardised
    here with training statistics (as the official dataset does with the embeddings); y: target (standardised scale)."""
    Model, crit, moe = _rba_modules()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cm, cs = Ctr.mean(0), Ctr.std(0)
    cs = np.where(cs < 1e-6, 1.0, cs)
    hyp = types.SimpleNamespace(num_experts=Str.shape[1], embedding_dim=Ctr.shape[1], hidden_dim=256, dropout=0.2)
    m = Model(hyp)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=15, factor=0.5)
    T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)  # noqa: E731
    St, Ct, Yt = T(Str), T((Ctr - cm) / cs), T(ytr)
    Sv, Cv, Yv = T(Sva), T((Cva - cm) / cs), T(yva)
    best, best_state, wait, ep_best = float("inf"), None, 0, -1
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(Yt))
        for i in range(0, len(Yt), batch):
            idx = perm[i:i + batch]
            nigs = m(St[idx], Ct[idx])
            loss = rba_loss(crit, nigs, rba_aggregate(moe, nigs), Yt[idx], risk)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), clip)
            opt.step()
        m.eval()
        with torch.no_grad():
            mu = rba_aggregate(moe, m(Sv, Cv))[0][:, 0]
            val = float(torch.mean(torch.abs(mu - Yv)))
        sch.step(val)
        if val < best:
            best, best_state, wait, ep_best = val, {k: v.clone() for k, v in m.state_dict().items()}, 0, ep
        else:
            wait += 1
            if wait >= patience:
                break
        if tag:
            claude_progress("-n", tag[0], tag[1] + f" epoch {ep + 1}/{epochs}")
    m.load_state_dict(best_state)
    m.eval()
    return {"model": m, "cm": cm, "cs": cs, "val_mae": best, "best_epoch": ep_best, "epochs_run": ep + 1}


def predict_rba(R, S, C):
    """Fused location, per-expert reliabilities r (n, K) and scaled nu (n, K)."""
    _, _, moe = _rba_modules()
    m = R["model"]
    T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)  # noqa: E731
    with torch.no_grad():
        Ct = T((C - R["cm"]) / R["cs"])
        nigs = m(T(S), Ct)
        mu = rba_aggregate(moe, nigs)[0][:, 0].numpy().astype(float)
        r = m.reliability_net(Ct).numpy().astype(float)
        nu = torch.cat([n[1] for n in nigs], 1).numpy().astype(float)
    return mu, r, nu


# ------------------------------------------------------------------ metrics and bootstrap (as exp. 46 analyze.py)
METRICS = ("rmse", "medae", "q95", "trim")


def met(a):
    if len(a) == 0:
        return dict.fromkeys(METRICS, float("nan"))
    s = np.sort(a)
    drop = max(1, int(np.floor(0.01 * len(s))))
    return {"rmse": float(np.sqrt(np.mean(s ** 2))), "medae": float(np.median(s)), "q95": float(np.quantile(s, 0.95)),
            "trim": float(np.sqrt(np.mean(s[:-drop] ** 2))) if len(s) > drop else float("nan")}


def cluster_boot(E, cl, pairs, rng, nb=2000, metrics=METRICS):
    ids = np.unique(cl)
    where = [np.where(cl == c)[0] for c in ids]
    rules = sorted({r for p in pairs for r in p})
    point = {r: met(E[r]) for r in rules}
    draws = {p: {m: [] for m in metrics} for p in pairs}
    for _ in range(nb):
        idx = np.concatenate([where[j] for j in rng.integers(0, len(ids), len(ids))])
        mm = {r: met(E[r][idx]) for r in rules}
        for a, b in pairs:
            for m in metrics:
                draws[(a, b)][m].append(mm[a][m] - mm[b][m])
    return {f"{a}-{b}": {m: {"diff": point[a][m] - point[b][m], "lo": float(np.nanpercentile(draws[(a, b)][m], 2.5)),
                             "hi": float(np.nanpercentile(draws[(a, b)][m], 97.5))} for m in metrics} for a, b in pairs}, len(ids)


def episodes(t, mask, gap=10):
    lab = -np.ones(len(t), int)
    idx = np.where(mask)[0]
    if len(idx):
        brk = np.r_[True, np.diff(t[idx]) > gap]
        lab[idx] = np.cumsum(brk) - 1
    return lab
