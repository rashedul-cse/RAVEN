"""Compute every number reported in the second revision from the v3 runs."""
import os, json, numpy as np, pandas as pd
import analysis3 as A

OUTD = 'v3'          # relative to the folder where cells start (results/)
os.makedirs(OUTD, exist_ok=True)
REMOTE = ['none', 'risk', 'detect', 'rtd', 'wrtd', 'drtd', 'artd', 'wartd', 'dwartd', 'ravenI', 'ravenI_int', 'ravenI_c0', 'ravenI_d64', 'ravenS']
HEUR = ['risk', 'detect', 'rtd', 'wrtd', 'drtd', 'artd', 'wartd', 'dwartd']
LOCAL = ['loc_full', 'loc_samp', 'loc_oracle', 'loc_P2', 'loc_P10', 'loc_P30', 'loc_fc', 'L_wartd', 'L_ravenI', 'L_ravenS', 'oracle']

def get(tag):
    df = A.key(A.load(tag)); acct = df[df.policy.str.startswith('flood')]; df = df[~df.policy.str.startswith('flood')]
    return df, acct

def setting_summary(tag):
    df, acct = get(tag)
    t = A.table(df, REMOTE + LOCAL)
    h = t[t.key.isin(HEUR)].sort_values('pct').iloc[-1].key
    out = dict(tag=tag, rounds=int(df['round'].nunique()), ndam=int(df.groupby('round').ncorr.first().sum()),
               wdam=float(df.groupby('round').wcorr.first().sum()), best_heur=h,
               d_wartd=A.diff_ci(df, 'ravenI', 'wartd'), d_best=A.diff_ci(df, 'ravenI', h), d_rtd=A.diff_ci(df, 'ravenI', 'rtd'),
               d_S_wartd=A.diff_ci(df, 'ravenS', 'wartd'), d_none=A.diff_ci(df, 'ravenI', 'none'),
               d_int=A.diff_ci(df, 'ravenI', 'ravenI_int'), d_c0=A.diff_ci(df, 'ravenI', 'ravenI_c0'), d_d64=A.diff_ci(df, 'ravenI', 'ravenI_d64'),
               d_wartd_wrtd=A.diff_ci(df, 'wartd', 'wrtd'))
    if 'L_ravenI' in set(df.key):
        out.update(d_L=A.diff_ci(df, 'L_ravenI', 'L_wartd'), d_Lloc=A.diff_ci(df, 'L_ravenI', 'loc_P10'), d_Lw_loc=A.diff_ci(df, 'L_wartd', 'loc_P10'),
                   d_LS_loc=A.diff_ci(df, 'L_ravenS', 'loc_P10'))
    if len(acct):
        out['flood'] = acct.groupby('policy').flood_per_report.mean().to_dict()
    t.to_csv(f'{OUTD}/table_{tag}.csv', index=False)
    return out, t, df

if __name__ == '__main__':
    import glob
    tags = sorted({os.path.basename(f).rsplit('_', 1)[0] for f in glob.glob(A.load.__globals__['OUT'] + '/*.csv') if '/exact_' not in f})
    res = {}
    for tag in tags:
        o, t, df = setting_summary(tag); res[tag] = o
        print(tag, o['rounds'], 'best heur', o['best_heur'], 'RAVEN-I - wartd', A.fmt_diff(o['d_wartd']), '- best', A.fmt_diff(o['d_best']))
    json.dump(res, open(f'{OUTD}/summary.json', 'w'), indent=1, default=float)
