"""Chunked, resumable experiment runner for simulator v4 (writes .cache/v4/{tag}_{k0:04d}.csv)."""
import os, time, copy
import numpy as np, pandas as pd
import raven4 as r4
from raven4_eval import RoundEval, POLICIES
from raven3_eval import round_stats

OUT = os.path.join(os.environ.get('CS_WORKDIR', '.'), '.cache', 'v4')
os.makedirs(OUT, exist_ok=True)

def _row(tag, r, pol, var, o, st):
    d = dict(tag=tag, round=r, policy=pol, variant=var); d.update(o); d.update(st); return d

def one_round(c, tag, r, seed, policies, est_variants=(), est_policies=(), contention=False, data_fn=None):
    rng = np.random.default_rng(seed); t0 = time.time()
    rd = data_fn(c, rng) if data_fn else r4.round_data_grid(c, rng)
    t_data = time.time() - t0
    ev = RoundEval(c, rd, seed + 1)
    st = round_stats(c, rd, ev); st['t_data'] = t_data; st['t0'] = rd.get('t0', np.nan)
    st['ncap'] = int(rd['cap'].sum())
    rows = []; staged = {}
    for p in policies:
        ts = time.time(); o = ev.run(p); o['sec'] = time.time() - ts
        if p not in ('oracle',) and hasattr(ev, 'last_staged'): staged[p] = ev.last_staged.copy()
        rows.append(_row(tag, r, p, 'base', o, st))
    for k in ('P10', 'P30', 'fc'):
        if any(p.startswith('loc_') for p in policies):
            st2 = dict(st); st2['flood_per_report'] = ev.local_flood_cost(k)
            rows.append(_row(tag, r, 'flood_' + k, 'acct', {}, st2))
    for est in est_variants:
        e2 = RoundEval(c, rd, seed + 1, rho_est=est)
        for p in est_policies:
            ts = time.time(); o = e2.run(p); o['sec'] = time.time() - ts
            if contention and p in staged:
                o['staged_diff'] = int((e2.last_staged != staged[p]).sum())
            rows.append(_row(tag, r, p, 'est_' + est, o, st))
    if contention:
        for p in ('none', 'ravenI', 'wartd'):
            if p in staged:
                cs = contention_stats_row(c, rd, staged[p]); rows.append(_row(tag, r, 'cont_' + p, 'acct', cs, st))
    return rows

def contention_stats_row(c, rd, staged):
    return r4.contention_stats(c, rd, staged)

def run_config(tag, kw, n_rounds, seed0, policies=POLICIES, chunk=10, log=print, cfg=None, **extra):
    c = cfg or r4.Cfg(**kw); done = 0; t0 = time.time()
    for k0 in range(0, n_rounds, chunk):
        fn = f'{OUT}/{tag}_{k0:04d}.csv'
        if os.path.exists(fn): done += chunk; continue
        rows = []
        for r in range(k0, min(k0 + chunk, n_rounds)):
            rows += one_round(c, tag, r, seed0 + 1000 * r, policies, **extra)
        pd.DataFrame(rows).to_csv(fn + '.tmp', index=False); os.replace(fn + '.tmp', fn)
        done += chunk
        log(f'{tag}: {min(done, n_rounds)}/{n_rounds} rounds, {time.time() - t0:.0f}s', flush=True)

def load(tag):
    import glob
    import re
    fs = sorted(f for f in glob.glob(f'{OUT}/{tag}_*.csv') if re.fullmatch(re.escape(tag) + r'_\d{4}\.csv', os.path.basename(f)))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()

def one_round_budgets(c, tag, r, seed, budgets, policies, data_fn=None):
    """Evaluate each policy at several audit budgets on the same round (same futures, faults and detections)."""
    rng = np.random.default_rng(seed); t0 = time.time()
    rd = data_fn(c, rng) if data_fn else r4.round_data_grid(c, rng)
    ev = RoundEval(c, rd, seed + 1)
    st = round_stats(c, rd, ev); st['t_data'] = time.time() - t0; st['t0'] = rd.get('t0', np.nan)
    rows = []; B0 = c.B
    try:
        for B in budgets:
            c.B = B
            for p in policies:
                if p == 'none' and B != budgets[0]: continue
                ts = time.time(); o = ev.run(p); o['sec'] = time.time() - ts; o['B'] = B
                rows.append(_row(tag, r, p, 'B%d' % B if p != 'none' else 'base', o, st))
    finally:
        c.B = B0
    return rows

def run_budgets(tag, kw, n_rounds, seed0, budgets, policies, chunk=10, data_fn=None):
    c = r4.Cfg(**kw); t0 = time.time()
    for k0 in range(0, n_rounds, chunk):
        fn = f'{OUT}/{tag}_{k0:04d}.csv'
        if os.path.exists(fn): continue
        rows = []
        for r in range(k0, min(k0 + chunk, n_rounds)):
            rows += one_round_budgets(c, tag, r, seed0 + 1000 * r, budgets, policies, data_fn=data_fn)
        pd.DataFrame(rows).to_csv(fn + '.tmp', index=False); os.replace(fn + '.tmp', fn)
        print(f'{tag}: {min(k0 + chunk, n_rounds)}/{n_rounds} rounds, {time.time() - t0:.0f}s', flush=True)
