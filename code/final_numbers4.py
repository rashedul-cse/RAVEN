"""Numbers for the third revision. Run from the results/ folder (writes into v4/)."""
import os, json, numpy as np, pandas as pd
import analysis3 as A3, analysis4 as A

os.makedirs('v4', exist_ok=True)
SETTINGS = [('default', 'Default', 4), ('tight', 'Tight deadline, slow reads', 4), ('eqw', 'Equal weights', 3),
            ('corr', 'Correlated 0.05', 3), ('corr10', 'Correlated 0.10', 3), ('mismatch', 'Mismatch', 3),
            ('loss', 'Loss, rate decay', 4), ('W2000', 'Backhaul 2 GB', 3), ('W8000', 'Backhaul 8 GB', 3),
            ('rsu25', 'RSU 25 MB/s', 3), ('rsu100', 'RSU 100 MB/s', 3), ('N120', '120 vehicles', 3), ('N240', '240 vehicles', 3), ('contended_r4', 'Contended RSUs', 4),
            ('lust60', 'LuST, 60', 4), ('lust120', 'LuST, 120', 4), ('lust240', 'LuST, 240', 4)]
rows = []
for tag, lab, v in SETTINGS:
    df = A.load(tag, v)
    if df.empty: print('missing', tag); continue
    df = df[df.variant == 'base']
    w = A.boot(df, 'ravenI', 'wartd'); r = A.boot(df, 'ravenI', 'rtd')
    row = dict(tag=tag, label=lab, rounds=int(df['round'].nunique()), d=100 * w[0], lo=100 * w[1], hi=100 * w[2], p=w[3],
               dr=100 * r[0], rlo=100 * r[1], rhi=100 * r[2], pr=r[3])
    if tag.startswith('lust'):
        cb = A.cluster_boot(df, 'ravenI', 'wartd', block=1); mb = A.cluster_boot(df, 'ravenI', 'wartd', block=3)
        cr = A.cluster_boot(df, 'ravenI', 'rtd', block=3)
        row.update(clo=100 * cb[1], chi=100 * cb[2], mlo=100 * mb[1], mhi=100 * mb[2], mrlo=100 * cr[1], mrhi=100 * cr[2],
                   n_t0=int(df['t0'].nunique()))
    rows.append(row)
F = pd.DataFrame(rows); F['p_holm'] = A.holm(F.p.values); F['pr_holm'] = A.holm(F.pr.values)
F.to_csv('v4/forest.csv', index=False)
pd.set_option('display.width', 250)
print(F.round(3).to_string(index=False))
