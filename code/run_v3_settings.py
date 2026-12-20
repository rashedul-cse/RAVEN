"""Simulator-v3 settings that the paper still reports (forest rows marked v3 in final_numbers4_settings.py, and the
capability sweep). These are the calls that produced .cache/v3/*.csv, as recorded in the analysis notebook.
Run with CS_WORKDIR set to the package root. The v4 runs (run_p1..p6, run_r4a/b) supersede v3 for default, loss and LuST."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runner3 as R

R.run_config('default', {}, 300, 31000000, est_variants=('alone', 'insert', 'recompute'), est_policies=('wartd', 'ravenI', 'ravenS'),
             split_policies=('ravenS',), scan_kinds=('oracle', 'fc', 'P30'), flood_sample=20)
for tag, kw in [('loss', dict(loss=True, rate_decay=True)), ('mismatch', dict(true_p_straight=0.75, speed_noise=0.15)),
                ('eqw', dict(w_levels=(1., 1., 1.))), ('corr', dict(group=6, gamma=0.05)), ('corr10', dict(group=6, gamma=0.10))]:
    R.run_config(tag, kw, 200, 32000000)
for tag, kw in [('cap0', dict(local_frac=0.0)), ('cap25', dict(local_frac=0.25)), ('cap50', dict(local_frac=0.5)),
                ('cap75', dict(local_frac=0.75)), ('cap50corr', dict(local_frac=0.5, cap_corr=True))]:
    R.run_config(tag, kw, 200, 33000000, scan_kinds=())
R.run_config('cap100', dict(local_frac=1.0), 200, 33000000)
for tag, kw, n in [('W2000', dict(W=2000.), 150), ('W8000', dict(W=8000.), 150), ('rsu25', dict(rsu_rate=25.), 150),
                   ('rsu100', dict(rsu_rate=100.), 150), ('N120', dict(N=120), 100), ('N240', dict(N=240), 60)]:
    R.run_config(tag, kw, n, 34000000, chunk=10)

if '--lust' in sys.argv:   # needs .cache/lust_out/box.npz (see sumo/run_lust.sh and lust_extract.py)
    import lust
    L = lust.Lust(); windows = np.arange(27000., 34201., 300.)
    fn = lambda c, rng: L.round_data(c, rng, windows)
    for tag, N, n in [('lust60', 60, 200), ('lust120', 120, 100), ('lust240', 240, 60)]:
        R.run_config(tag, dict(N=N, loss=True, rate_decay=True), n, 35000000, chunk=10, data_fn=fn, flood_sample=10)
