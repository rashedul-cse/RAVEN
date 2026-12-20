import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import runner4 as R
R.run_config('default', {}, 300, 31000000, est_variants=('alone',), est_policies=('none','ravenI','wartd'), contention=True)
R.run_config('unlimited', dict(rsu_rate=1e6), 200, 31000000, contention=True)
R.run_config('congested', dict(L=1500., N=120, n_rsu=4, rsu_rate=10., W=8000.), 150, 36000000,
             est_variants=('alone','insert','recompute'), est_policies=('none','wartd','ravenI','ravenS'), contention=True)
