import sys, numpy as np; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import runner4 as R, lust4
R.run_config('loss', dict(loss=True, rate_decay=True), 200, 32000000)
L=lust4.Lust4(); windows=np.arange(27000., 34201., 300.)
fn=lambda c, rng: L.round_data(c, rng, windows)
for tag,N,n in [('lust60',60,200),('lust120',120,100),('lust240',240,60)]:
    R.run_config(tag, dict(N=N, loss=True, rate_decay=True), n, 35000000, data_fn=fn)
