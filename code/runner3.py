"""Chunked, resumable experiment runner for simulator v3.
Each chunk of rounds is written to .cache/v3/{tag}_{k0:04d}.csv; finished chunks are skipped on rerun."""
import os, time, copy
import numpy as np, pandas as pd
import raven3 as r3
from raven3_eval import RoundEval, POLICIES, round_stats

OUT = os.path.join(os.environ.get('CS_WORKDIR', '.'), '.cache', 'v3')
os.makedirs(OUT, exist_ok=True)

def _row(tag, r, pol, var, o, st):
    d = dict(tag=tag, round=r, policy=pol, variant=var); d.update(o); d.update(st); return d

def one_round(c, tag, r, seed, policies, est_variants=(), est_policies=(), split_policies=(),
              scan_kinds=(), flood_sample=0, data_fn=None):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    rd = data_fn(c, rng) if data_fn else r3.round_data_grid(c, rng)
    t_data = time.time() - t0
    rows = []
    ev = RoundEval(c, rd, seed + 1)
    st = round_stats(c, rd, ev); st['t_data'] = t_data
    for p in policies:
        ts = time.time(); o = ev.run(p); o['sec'] = time.time() - ts
        rows.append(_row(tag, r, p, 'base', o, st))
    for est in est_variants:
        e2 = RoundEval(c, rd, seed + 1, rho_est=est)
        for p in est_policies:
            ts = time.time(); o = e2.run(p); o['sec'] = time.time() - ts
            rows.append(_row(tag, r, p, 'est_' + est, o, st))
    if split_policies:
        c2 = copy.copy(c); c2.est_split = True
        e3 = RoundEval(c2, rd, seed + 1)
        for p in split_policies:
            ts = time.time(); o = e3.run(p); o['sec'] = time.time() - ts
            rows.append(_row(tag, r, p, 'split', o, st))
    for hk in scan_kinds:               # hybrids driven by another local-report mechanism
        e4 = RoundEval(c, rd, seed + 1, hybrid_local=hk)
        for p in ('L_wartd', 'L_ravenI'):
            ts = time.time(); o = e4.run(p); o['sec'] = time.time() - ts
            rows.append(_row(tag, r, p, 'hyb_' + hk, o, st))
    if flood_sample:
        for k in ('P10', 'P2', 'P30'):
            st2 = dict(st); st2['flood_per_report'] = ev.local_flood_cost(k, flood_sample, np.random.default_rng(seed + 7))
            rows.append(_row(tag, r, 'flood_' + k, 'acct', {}, st2))
    return rows

def run_config(tag, kw, n_rounds, seed0, policies=POLICIES, chunk=20, log=print, **extra):
    c = r3.Cfg(**kw); done = 0; t0 = time.time()
    for k0 in range(0, n_rounds, chunk):
        fn = f'{OUT}/{tag}_{k0:04d}.csv'
        if os.path.exists(fn): done += chunk; continue
        rows = []
        for r in range(k0, min(k0 + chunk, n_rounds)):
            rows += one_round(c, tag, r, seed0 + 1000 * r, policies, **extra)
        pd.DataFrame(rows).to_csv(fn + '.tmp', index=False); os.replace(fn + '.tmp', fn)
        done += chunk
        log(f'{tag}: {min(done, n_rounds)}/{n_rounds} rounds, {time.time() - t0:.0f}s')

def load(tag=None):
    import glob
    fs = sorted(glob.glob(f'{OUT}/{tag + "_" if tag else ""}*.csv'))
    fs = [f for f in fs if not f.endswith('.tmp') and '/exact_' not in f]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
