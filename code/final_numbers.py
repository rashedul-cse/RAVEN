"""Print every number used in the revised Section 5 and write the LaTeX headline-table body."""
import os, json, numpy as np, pandas as pd
import analysis3 as A, results3 as R3

SETTINGS = [('default', 'Default (grid)'), ('eqw', 'Equal weights'), ('corr', r'Correlated, $\gamma=0.05$'), ('corr10', r'Correlated, $\gamma=0.10$'),
            ('mismatch', 'Mobility mismatch'), ('loss', 'Packet loss and rate decay'), ('W2000', 'Backhaul 2 GB'), ('W8000', 'Backhaul 8 GB'),
            ('rsu25', 'RSU 25 MB/s'), ('rsu100', 'RSU 100 MB/s'), ('N120', '120 vehicles'), ('N240', '240 vehicles'),
            ('lust60', 'LuST, 60 vehicles'), ('lust120', 'LuST, 120 vehicles'), ('lust240', 'LuST, 240 vehicles')]
summ = {}
for tag, lab in SETTINGS:
    try:
        o, t, df = R3.setting_summary(tag)
    except Exception as e:
        print('missing', tag, e); continue
    summ[tag] = o
    tt = t.set_index('key')
    print(f"\n== {tag} ({o['rounds']} rounds, {o['ndam']} damaged, weight {o['wdam']:.0f}); strongest heuristic {o['best_heur']} {tt.loc[o['best_heur'],'pct']:.1f}%")
    print('   ' + '  '.join(f"{k}={tt.loc[k,'pct']:.1f}" for k in ['none', 'rtd', 'wrtd', 'artd', 'wartd', 'dwartd', 'ravenI', 'ravenS', 'loc_P10', 'L_wartd', 'L_ravenI', 'oracle'] if k in tt.index))
    for name, key in [('I-wartd', 'd_wartd'), ('I-best', 'd_best'), ('I-rtd', 'd_rtd'), ('S-wartd', 'd_S_wartd'), ('I-none', 'd_none'), ('I-int', 'd_int'),
                      ('I-c0', 'd_c0'), ('I-d64', 'd_d64'), ('wartd-wrtd', 'd_wartd_wrtd'), ('L_I-L_w', 'd_L'), ('L_I-loc', 'd_Lloc'), ('L_w-loc', 'd_Lw_loc'), ('L_S-loc', 'd_LS_loc')]:
        if key in o: print(f'   {name:10s} {A.fmt_diff(o[key])}')
    if 'flood' in o: print('   flood per report', {k: round(v, 2) for k, v in o['flood'].items()})
json.dump(summ, open('v3/summary.json', 'w'), indent=1, default=float)

# forest data: RAVEN-I minus weighted adaptive RTD and minus the strongest evaluated heuristic
rows = []
for tag, lab in SETTINGS:
    if tag in summ:
        o = summ[tag]; rows.append(dict(tag=tag, label=lab, d=100 * o['d_wartd'][0], lo=100 * o['d_wartd'][1], hi=100 * o['d_wartd'][2],
                                        db=100 * o['d_best'][0], blo=100 * o['d_best'][1], bhi=100 * o['d_best'][2], best=o['best_heur'],
                                        dr=100 * o['d_rtd'][0], rlo=100 * o['d_rtd'][1], rhi=100 * o['d_rtd'][2]))
pd.DataFrame(rows).to_csv('v3/forest.csv', index=False)

# headline table (default)
df, acct = R3.get('default'); t = A.table(df, R3.REMOTE + R3.LOCAL).set_index('key'); n = df['round'].nunique()
fl = acct.groupby('policy').flood_per_report.mean()
per = {'loc_P2': 'flood_P2', 'loc_P10': 'flood_P10', 'loc_P30': 'flood_P30', 'L_wartd': 'flood_P10', 'L_ravenI': 'flood_P10', 'L_ravenS': 'flood_P10'}
order = ['none', 'risk', 'detect', 'rtd', 'wrtd', 'drtd', 'artd', 'wartd', 'dwartd', 'ravenI', 'ravenI_c0', 'ravenI_d64', 'ravenS', None,
         'loc_full', 'loc_samp', 'loc_fc', 'loc_P10', 'loc_oracle', None, 'L_wartd', 'L_ravenI', 'L_ravenS', None, 'oracle']
lines = []
for k in order:
    if k is None: lines.append(r'\midrule'); continue
    r = t.loc[k]
    msgs = r.aud_tx / n
    if k.startswith('loc_') or k.startswith('L_'):
        msgs += r.local_msgs / n * fl.get(per.get(k, 'flood_P10'), np.nan)
    aud = f"{int(r.timely):,}" if r.audits > 0 else '--'
    lines.append(f"{A.NAMES[k]} & {r.pct:.1f}\\% ({r.lo:.1f}--{r.hi:.1f}) & {r.restored} & {r.det:,} & {aud} & {r.unnec_GB / n:.2f} & {msgs:,.0f} \\\\")
open('v3/headline_rows.tex', 'w').write('\n'.join(lines))
print('\n'.join(lines))
print('audits issued', {k: int(t.loc[k, 'audits']) for k in ['ravenS', 'L_ravenS', 'ravenI']})
