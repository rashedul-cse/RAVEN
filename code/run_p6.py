import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import runner4 as R
pol=['none','rtd','wrtd','artd','wartd','dwartd','ravenI','ravenI_c0','ravenI_d256','ravenS','loc_P10','L_wartd','L_ravenI','oracle']
R.run_config('contended', dict(L=1500., N=120, n_rsu=4, rsu_rate=20., W=8000., size_min=100., size_max=400.), 150, 38000000, policies=pol,
             est_variants=('alone','insert','recompute'), est_policies=('none','wartd','ravenI'), contention=True)
