import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import runner4 as R
pol=['none','rtd_d16','rtd','rtd_d256','artd','wrtd_d16','wrtd','wrtd_d256','wartd','ravenI_d16','ravenI_d64','ravenI_d256','ravenI','ravenS','oracle']
R.run_config('tight', dict(Tc=60., read_rate=5.), 200, 37000000, policies=pol)
