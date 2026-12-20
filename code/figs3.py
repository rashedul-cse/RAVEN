"""Figures for the second revision. Exec'd in a cell after the figure-style helpers are loaded."""
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
import analysis3 as A

# The original figures were drawn with a plotting-style helper library that is not part of this package.
# These stand-ins keep the script runnable with plain matplotlib (layout checks become no-ops).
for _n in ('check_figure', 'apply_figure_style', 'panel_letter', 'set_frame', 'goodness_arrow'):
    if _n not in globals():
        globals()[_n] = lambda *a, **k: None


def fig_capability(path='v3/fig_capability.png'):
    caps = [('cap0', 0), ('cap25', 25), ('cap50', 50), ('cap75', 75), ('cap100', 100)]
    series = {'loc_P10': ('Local periodic scan only', 'o', '#7f7f7f', -2), 'L_wartd': ('Local + weighted adaptive RTD', 's', '#c97b12', 0),
              'L_ravenI': ('Local + RAVEN-I', 'D', '#1f5fa8', 2), 'ravenI': ('RAVEN-I, remote only', '^', '#1f5fa8', 0)}
    vals = {k: [] for k in series}
    for tag, x in caps:
        df = A.key(A.load(tag)); df = df[~df.policy.str.startswith('flood')]
        for k in series:
            e, lo, hi = A.ratio_ci(df, k); vals[k].append((x, 100 * e, 100 * lo, 100 * hi))
    dfc = A.key(A.load('cap50corr')); dfc = dfc[~dfc.policy.str.startswith('flood')]
    corr = {k: 100 * A.ratio_ci(dfc, k)[0] for k in ['loc_P10', 'L_ravenI']}
    for k in vals: print(k, [(x, round(e, 1)) for x, e, _, _ in vals[k]])
    print('capability concentrated at 50%', {k: round(v, 1) for k, v in corr.items()})
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    for k, (lab, m, col, off) in series.items():
        a = np.array(vals[k])
        ax.errorbar(a[:, 0] + off, a[:, 1], yerr=[a[:, 1] - a[:, 2], a[:, 3] - a[:, 1]], marker=m, ms=4, color=col,
                    ls='--' if k == 'ravenI' else '-', lw=1.2, elinewidth=0.8, capsize=0, label=lab, mfc='white' if k == 'ravenI' else col)
    for k in ['loc_P10', 'L_ravenI']:
        lab, m, col, off = series[k]
        ax.plot([50 + off], [corr[k]], marker=m, ms=5, mfc='white', mec=col, ls='none')
    ax.set_xlabel('Vehicles able to self-scan (%)'); ax.set_ylabel('Weighted restoration (%)')
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_ylim(5, 42); ax.margins(x=0.05)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7, handlelength=2.0, columnspacing=0.8, borderaxespad=0.1)
    fig.savefig(path); check_figure(fig, path, final_width_in=3.5, min_pt=7); plt.close(fig)

def fig_forest(path='v3/fig_forest.png'):
    f = pd.read_csv('v3/forest.csv')
    lab = {'Default (grid)': 'Default', 'Packet loss and rate decay': 'Loss, rate decay', 'Correlated, $\\gamma=0.05$': 'Correlated 0.05', 'Correlated, $\\gamma=0.10$': 'Correlated 0.10', 'Mobility mismatch': 'Mismatch', 'LuST, 60 vehicles': 'LuST, 60', 'LuST, 120 vehicles': 'LuST, 120', 'LuST, 240 vehicles': 'LuST, 240'}
    f['lab'] = f.label.map(lambda s: lab.get(s, s)).str.replace(r'$\gamma=', 'γ=', regex=False).str.replace('$', '', regex=False)
    y = np.arange(len(f))[::-1]
    fig, ax = plt.subplots(figsize=(2.6, 3.9))
    ax.axvline(0, color='#6B6B6B', lw=0.8)
    ax.errorbar(f.d, y + 0.16, xerr=[f.d - f.lo, f.hi - f.d], fmt='o', ms=4, color='#1f5fa8', elinewidth=1, capsize=0, label='vs weighted adaptive RTD')
    ax.errorbar(f.dr, y - 0.16, xerr=[f.dr - f.rlo, f.rhi - f.dr], fmt='o', ms=4, mfc='white', color='#1f5fa8', elinewidth=1, capsize=0, label='vs RTD')
    ax.set_yticks(y); ax.set_yticklabels(f.lab)
    ax.set_xlabel('RAVEN-I minus heuristic\n(points of damaged weight)')
    ax.axhline(2.5, color='#BBBBBB', lw=0.6, ls=':')
    ax.legend(loc='lower center', bbox_to_anchor=(0.4, 1.0), ncol=1, fontsize=7, borderaxespad=0.1); ax.margins(y=0.02)
    fig.savefig(path); check_figure(fig, path, final_width_in=3.5, min_pt=7); plt.close(fig)
    print(f[['tag', 'd', 'lo', 'hi', 'dr', 'rlo', 'rhi']].round(2).to_string(index=False))
