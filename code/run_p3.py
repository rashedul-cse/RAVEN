import sys, os, json; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import pandas as pd, exact_multi as X
out=__import__('os').environ['CS_WORKDIR']+'/.cache/v4/exact_multi.csv'; rows=[]
done=set()
if os.path.exists(out):
    old=pd.read_csv(out); rows=old.to_dict('records'); done={(r['N'],r['seed']) for r in rows}
for N in (6,8,10):
    for k in range(50):
        seed=41000000+1000*N+k
        if (N,seed) in done: continue
        rows+=X.run_instance(N, seed)
        if k%10==9:
            pd.DataFrame(rows).to_csv(out,index=False); print(N,k+1,flush=True)
pd.DataFrame(rows).to_csv(out,index=False); print('done',flush=True)
