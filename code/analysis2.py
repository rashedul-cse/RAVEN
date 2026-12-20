
import numpy as np, pandas as pd
from runner import load
NAMES={'none':'No audit','risk':'Risk-first','detect':'Detection-max','rtd':'RTD','ravenI':'RAVEN-I','ravenS':'RAVEN-S',
       'local_full':'Local full scan','local_samp':'Local sampled','local_inc':'Local incremental','L_rtd':'Local + RTD',
       'L_ravenI':'Local + RAVEN-I','L_ravenS':'Local + RAVEN-S','oracle':'Clairvoyant reference'}
def pivot(df, metric):
    return df.pivot_table(index='round', columns='policy', values=metric, aggfunc='first')
def ratio_ci(df, policy, metric='wrest', denom='wcorr', B=2000, seed=0):
    sub=df[df.policy==policy].sort_values('round'); x=sub[metric].values; d=sub[denom].values
    rng=np.random.default_rng(seed); idx=rng.integers(0,len(x),(B,len(x)))
    return x.sum()/d.sum(), *np.percentile(x[idx].sum(1)/d[idx].sum(1),[2.5,97.5])
def diff_ci(df, a, b, metric='wrest', denom='wcorr', B=2000, seed=1):
    pa=df[df.policy==a].set_index('round')[metric]; pb=df[df.policy==b].set_index('round')[metric]
    dd=df[df.policy==a].set_index('round')[denom]
    common=pa.index.intersection(pb.index); x=(pa[common]-pb[common]).values; d=dd[common].values
    rng=np.random.default_rng(seed); idx=rng.integers(0,len(x),(B,len(x)))
    bs=x[idx].sum(1)/d[idx].sum(1)          # pooled ratio recomputed in every resample
    return x.sum()/d.sum(), *np.percentile(bs,[2.5,97.5])
def table(df, policies, metric='wrest', denom='wcorr'):
    rows=[]
    for p in policies:
        if p not in set(df.policy): continue
        e,lo,hi=ratio_ci(df,p,metric,denom); s=df[df.policy==p]
        rows.append(dict(policy=p, name=NAMES.get(p,p), ratio=e, lo=lo, hi=hi, restored=int(s.rest.sum()), wrestored=s.wrest.sum(),
                         det=int(s.det.sum()), audits=int(s.naud.sum()), timely_audits=int(s.timely_aud.sum()),
                         unnec_GB=s.unnec_bytes.sum()/1000, audit_kB=s.audit_bytes.sum()/1000, sec_mean=s.sec.mean(), sec_p95=s.sec.quantile(0.95)))
    return pd.DataFrame(rows)
