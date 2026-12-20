"""Statistics for the third revision: paired bootstrap p-values with Holm adjustment, and cluster / moving-block
bootstrap over LuST start times."""
import numpy as np, pandas as pd
import analysis3 as A3, runner4 as R4

def load(tag, version):
    df = R4.load(tag) if version == 4 else A3.load(tag)
    df = A3.key(df)
    return df

def paired(df, a, b, metric='wrest'):
    pa = df[df.key == a].set_index('round'); pb = df[df.key == b].set_index('round')
    cm = pa.index.intersection(pb.index)
    return (pa.loc[cm, metric] - pb.loc[cm, metric]).values, pa.loc[cm, 'wcorr'].values, pa.loc[cm, 't0'].values if 't0' in pa else None

def boot(df, a, b, B=50000, seed=1):
    x, d, _ = paired(df, a, b)
    idx = np.random.default_rng(seed).integers(0, len(x), (B, len(x)))
    bs = x[idx].sum(1) / d[idx].sum(1); est = x.sum() / d.sum()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return est, lo, hi, p

def holm(ps):
    ps = np.asarray(ps); m = len(ps); order = np.argsort(ps); adj = np.empty(m); run = 0
    for r, k in enumerate(order):
        run = max(run, (m - r) * ps[k]); adj[k] = min(1.0, run)
    return adj

def cluster_boot(df, a, b, B=10000, seed=2, block=1):
    """Resample LuST start times (clusters) with replacement; block>1 uses circular moving blocks of
    consecutive start times, since 600 s windows that start 300 s apart overlap."""
    x, d, t0 = paired(df, a, b)
    ts = np.unique(t0); k = len(ts); pos = {t: j for j, t in enumerate(ts)}
    cx = np.zeros(k); cd = np.zeros(k)
    for xi, di, ti in zip(x, d, t0): cx[pos[ti]] += xi; cd[pos[ti]] += di
    rng = np.random.default_rng(seed); nb = int(np.ceil(k / block)); bs = np.empty(B)
    for r in range(B):
        starts = rng.integers(0, k, nb); sel = np.concatenate([(s + np.arange(block)) % k for s in starts])[:k]
        bs[r] = cx[sel].sum() / cd[sel].sum()
    return x.sum() / d.sum(), *np.percentile(bs, [2.5, 97.5])

def fmt(t, p=None):
    s = f'{100*t[0]:+.1f} ({100*t[1]:.1f} to {100*t[2]:.1f})'
    return s + (f' p={p:.3f}' if p is not None else '')

def signflip(df, a, b, B=50000, seed=3, chunk=5000):
    """Paired sign-flip randomisation test of H0: the two policies are exchangeable within each round.
    Statistic: pooled difference sum_r d_r / sum_r W_r. Two-sided p = (1 + #{|T*| >= |T|}) / (1 + B)."""
    x, d, _ = paired(df, a, b); T = x.sum() / d.sum(); rng = np.random.default_rng(seed); cnt = 0; done = 0
    while done < B:
        k = min(chunk, B - done); s = rng.choice((-1.0, 1.0), size=(k, len(x)))
        cnt += int((np.abs((s * x).sum(1) / d.sum()) >= abs(T) - 1e-15).sum()); done += k
    return T, (1 + cnt) / (1 + B)

def boot_p(df, a, b, B=50000, seed=1):
    """Percentile-bootstrap two-sided p: 2 * min(P*(T* <= 0), P*(T* >= 0)), rounds resampled in pairs."""
    x, d, _ = paired(df, a, b); rng = np.random.default_rng(seed); le = ge = 0; done = 0
    while done < B:
        k = min(5000, B - done); idx = rng.integers(0, len(x), (k, len(x)))
        bs = x[idx].sum(1) / d[idx].sum(1); le += int((bs <= 0).sum()); ge += int((bs >= 0).sum()); done += k
    return min(1.0, 2 * min(le, ge) / B)
