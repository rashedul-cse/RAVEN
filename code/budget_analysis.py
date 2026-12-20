"""Audit-budget sweep summary (round-4 R6): weighted restoration and gain over no audit, by budget."""
import sys, numpy as np, pandas as pd
import runner4 as R4, analysis4 as A

def summarise(tag, B=10000):
    df = R4.load(tag); none = df[df.policy == 'none'].set_index('round')
    W = none.wcorr.sum(); out = []
    for (p, b), g in df[df.policy != 'none'].groupby(['policy', 'B']):
        g = g.set_index('round'); x = (g.wrest - none.wrest.loc[g.index]).values; d = none.wcorr.loc[g.index].values
        idx = np.random.default_rng(1).integers(0, len(x), (B, len(x))); bs = x[idx].sum(1) / d[idx].sum(1)
        out.append(dict(policy=p, B=int(b), pct=100 * g.wrest.sum() / W, gain=100 * x.sum() / d.sum(),
                        glo=100 * np.percentile(bs, 2.5), ghi=100 * np.percentile(bs, 97.5), naud=g.naud.mean()))
    return pd.DataFrame(out), df

def diff(df, a, b, B, nboot=10000):
    x = df[(df.policy == a) & (df.B == B)].set_index('round'); y = df[(df.policy == b) & (df.B == B)].set_index('round')
    cm = x.index.intersection(y.index); dd = (x.wrest.loc[cm] - y.wrest.loc[cm]).values; w = x.wcorr.loc[cm].values
    idx = np.random.default_rng(2).integers(0, len(dd), (nboot, len(dd))); bs = dd[idx].sum(1) / w[idx].sum(1)
    return 100 * dd.sum() / w.sum(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
