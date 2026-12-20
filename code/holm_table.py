"""Multiple-testing table (round-4 R2): RAVEN-I vs weighted adaptive RTD and vs RTD in 17 settings.
Primary test: two-sided paired sign-flip randomisation test, 50,000 draws; secondary: percentile-bootstrap p,
50,000 resamples. Holm adjustment within each comparison family (17 settings). Run from results/."""
import pandas as pd, analysis4 as A
from final_numbers4_settings import SETTINGS
rows = []
for tag, lab, v in SETTINGS:
    df = A.load(tag, v); df = df[df.variant == 'base']
    for comp in ['wartd', 'rtd']:
        T, psf = A.signflip(df, 'ravenI', comp); pb = A.boot_p(df, 'ravenI', comp)
        rows.append(dict(tag=tag, label=lab, comp=comp, n=int(df['round'].nunique()), diff=100 * T, p_signflip=psf, p_boot=pb))
H = pd.DataFrame(rows)
for comp in ['wartd', 'rtd']:
    m = H.comp == comp; H.loc[m, 'holm_signflip'] = A.holm(H.loc[m, 'p_signflip'].values); H.loc[m, 'holm_boot'] = A.holm(H.loc[m, 'p_boot'].values)
H.to_csv('v4/holm_tests.csv', index=False); print(H.round(4).to_string(index=False))
