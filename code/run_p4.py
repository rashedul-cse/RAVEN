import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import pandas as pd, hybrid_valid as H
rows=[]
for k in range(60):
    rows+=H.instance(42000000+1000*k, S=40)
pd.DataFrame(rows).to_csv(__import__('os').environ['CS_WORKDIR']+'/.cache/v4/hybrid_valid.csv',index=False); print('done',flush=True)
