
import os, numpy as np, pandas as pd, time
from raven2_eval import *

OUT=os.environ['CS_WORKDIR']+'/.cache/v2'
os.makedirs(OUT, exist_ok=True)

def subsample(rd, m):
    r=dict(rd)
    for k in ['rid','R','tstar','loc_s','dl_alone','dlc']: r[k]=rd[k][:m+1]
    r['aud']={d:a[:m+1] for d,a in rd['aud'].items()}
    return r

def run_config(tag, kw, n_rounds, seed0, policies=POLICIES, variants=None, chunk=25, log=print):
    """variants: list of (name, dict(scan_rate=..., conditional=..., msel=..., policies=[...]))"""
    c=Cfg(**kw)
    for k0 in range(0, n_rounds, chunk):
        fn=f'{OUT}/{tag}_{k0:04d}.csv'
        if os.path.exists(fn): continue
        rows=[]; t0=time.time()
        for r in range(k0, min(n_rounds, k0+chunk)):
            rd=round_data(c, np.random.default_rng(seed0+r))
            vlist=[('main', dict(policies=policies))]+(variants or [])
            for vname, vopt in vlist:
                m=vopt.get('msel')
                rdu=subsample(rd, m) if m else rd
                cu=Cfg(**{**kw, 'M': m}) if m else c
                ev=RoundEval(cu, rdu, seed0+500000+r, scan_rate=vopt.get('scan_rate'), conditional=vopt.get('conditional', True))
                if vname=='main': st=round_stats(c, rd, ev)
                for p in vopt['policies']:
                    ts=time.time(); o=ev.run(p); o['sec']=time.time()-ts
                    rows.append(dict(tag=tag, variant=vname, round=r, policy=p, **o, **st))
        pd.DataFrame(rows).to_csv(fn, index=False)
        log(f'{tag} rounds {k0}-{min(n_rounds,k0+chunk)-1} done in {time.time()-t0:.0f}s')

def load(tag=None):
    import glob
    fs=sorted(glob.glob(f'{OUT}/*.csv'))
    if tag: fs=[f for f in fs if os.path.basename(f).startswith(tag+'_')]
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else pd.DataFrame()
