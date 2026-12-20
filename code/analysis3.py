import numpy as np, pandas as pd
from runner3 import load

NAMES = {'none': 'No audit', 'risk': 'Risk-first', 'detect': 'Detection-max', 'rtd': 'RTD', 'wrtd': 'Weighted RTD',
         'drtd': 'Density RTD', 'artd': 'Adaptive RTD', 'wartd': 'Weighted adaptive RTD', 'dwartd': 'Density weighted adaptive RTD',
         'ravenI': 'RAVEN-I', 'ravenI_int': 'RAVEN-I (integrity only)', 'ravenI_c0': 'RAVEN-I ($c_i=0$)', 'ravenI_d64': 'RAVEN-I (64 blocks)',
         'ravenS': 'RAVEN-S', 'loc_full': 'Local full scan', 'loc_samp': 'Local sampled check', 'loc_oracle': 'Local incremental (oracle)',
         'loc_P2': 'Local periodic, 2 s', 'loc_P10': 'Local periodic, 10 s', 'loc_P30': 'Local periodic, 30 s', 'loc_fc': 'Local forecast-based',
         'L_wartd': 'Local + weighted adaptive RTD', 'L_ravenI': 'Local + RAVEN-I', 'L_ravenS': 'Local + RAVEN-S', 'oracle': 'Clairvoyant reference'}

def key(df):
    df = df.copy(); df['key'] = np.where(df.variant == 'base', df.policy, df.policy + '|' + df.variant); return df

def series(df, k, metric='wrest'):
    return df[df.key == k].set_index('round')[metric]

def ratio_ci(df, k, metric='wrest', B=2000, seed=0):
    s = df[df.key == k].sort_values('round'); x = s[metric].values; d = s['wcorr'].values
    idx = np.random.default_rng(seed).integers(0, len(x), (B, len(x)))
    return x.sum() / d.sum(), *np.percentile(x[idx].sum(1) / d[idx].sum(1), [2.5, 97.5])

def diff_ci(df, a, b, metric='wrest', B=2000, seed=1):
    pa = series(df, a, metric); pb = series(df, b, metric); dd = series(df, a, 'wcorr')
    cm = pa.index.intersection(pb.index); x = (pa[cm] - pb[cm]).values; d = dd[cm].values
    idx = np.random.default_rng(seed).integers(0, len(x), (B, len(x)))
    bs = x[idx].sum(1) / d[idx].sum(1)
    return x.sum() / d.sum(), *np.percentile(bs, [2.5, 97.5])

def table(df, keys):
    rows = []
    for k in keys:
        if k not in set(df.key): continue
        e, lo, hi = ratio_ci(df, k); s = df[df.key == k]
        rows.append(dict(key=k, name=NAMES.get(k.split('|')[0], k), pct=100 * e, lo=100 * lo, hi=100 * hi, restored=int(s.rest.sum()),
                         det=int(s.det.sum()), audits=int(s.naud.sum()), timely=int(s.timely_aud.sum()),
                         unnec_GB=s.unnec_bytes.sum() / 1000, aud_tx=s.aud_v2v_tx.sum(), aud_dup=s.aud_v2v_dup.sum(),
                         local_msgs=s.local_msgs.sum() if 'local_msgs' in s else 0, sec_mean=s.sec.mean() * 1000, sec_p95=s.sec.quantile(.95) * 1000))
    return pd.DataFrame(rows)

def fmt_diff(t):
    e, lo, hi = t; return f'{100*e:+.1f} ({100*lo:.1f} to {100*hi:.1f})'
