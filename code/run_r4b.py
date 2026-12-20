import sys, numpy as np; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import runner4 as R, lust4
POL=['none','rtd','artd','wartd','ravenI','ravenS','ravenP']
L=lust4.Lust4(); windows=np.arange(27000., 34201., 300.)
fn=lambda c, rng: L.round_data(c, rng, windows)
R.run_budgets('budget_lust60', dict(N=60, loss=True, rate_decay=True), 200, 35000000, [1,2,3,4,6,8,12], POL, data_fn=fn)
pol=['none','rtd','wrtd','artd','wartd','dwartd','ravenI','ravenI_c0','ravenI_d256','ravenS','loc_P10','L_wartd','L_ravenI','oracle']
R.run_config('contended_r4', dict(L=1500., N=120, n_rsu=4, rsu_rate=20., W=8000., size_min=100., size_max=400.), 150, 38000000, policies=pol, contention=True)
for tag,kw in [('delay_tight_2',dict(Tc=60., read_rate=5., decision_delay=2.)),('delay_tight_5',dict(Tc=60., read_rate=5., decision_delay=5.)),('delay_tight_10',dict(Tc=60., read_rate=5., decision_delay=10.))]:
    R.run_config(tag, kw, 200, 37000000, policies=['none','wartd','artd','ravenI','ravenS'])
