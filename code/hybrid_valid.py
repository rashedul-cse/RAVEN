"""Hybrid index validation (round-3 R7): value of one remote audit given periodic local reports.
Reference value of audit (i,d): expected restored weight with the audit minus without it, under the implemented
staging rule, the controller's futures and S independent fault draws per future (paired across candidates)."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import raven4 as r4
from raven4_eval import RoundEval

def instance(seed, S=30, kind='P10'):
    c = r4.Cfg(N=20, L=1500., n_rsu=6, M=100, local_frac=0.5, pa=0.6, pb=4.0)
    rd = r4.round_data_grid(c, np.random.default_rng(seed))
    evs = [RoundEval(c, rd, seed + 7 + 13 * k) for k in range(S)]
    base = np.array([e.scen_value([], kind) for e in evs])
    cand = [(i, d) for i in range(c.N) for d in c.depths if rd['size'][i] <= c.W]
    truth = np.array([np.mean([e.scen_value([x], kind) for e in evs] - base) for x in cand])
    e0 = evs[0]
    hyb = {d: e0.index('d%d' % d, kind)[0] for d in c.depths}
    rem = {d: e0.index('d%d' % d, None)[0] for d in c.depths}
    ell = e0.ellv(kind); w = rd['w']
    lw = {d: e0.pm * e0.shat[d] * e0.qhat[d] * e0.rbase * w * (1 - ell) for d in c.depths}
    sc = {'hybrid RAVEN-I': np.array([hyb[d][i] for i, d in cand]),
          'remote-only RAVEN-I': np.array([rem[d][i] for i, d in cand]),
          'hybrid weighted adaptive RTD': np.array([lw[d][i] for i, d in cand])}
    out = []
    cap = rd['cap']
    for m, v in sc.items():
        rho = spearmanr(v, truth).correlation if np.std(v) > 0 and np.std(truth) > 0 else np.nan
        top = truth[int(np.argmax(v))]; mx = truth.max()
        out.append(dict(seed=seed, method=m, spearman=rho, top1=top / mx if mx > 1e-9 else np.nan, maxgain=mx,
                        top_capable=bool(cap[cand[int(np.argmax(v))][0]]), ncap=int(cap.sum())))
    return out
