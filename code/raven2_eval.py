
import numpy as np
from raven2 import *

POLICIES=['none','risk','detect','rtd','ravenI','ravenS','local_full','local_samp','local_inc','L_rtd','L_ravenI','L_ravenS','oracle']

def local_evidence(c, rd, flt, kind, scan_rate):
    F,N=flt['C'].shape; nb=rd['nblk']
    if kind=='inc':
        ts=rd['tstar']; k=np.where(ts>=0, np.minimum(nb[None,:], np.floor(ts*c.dt*scan_rate/c.blk)), 0)
    elif kind=='full':
        nc=int(c.Tc/c.dt); tau=np.ceil(rd['size']/scan_rate/c.dt).astype(int); ok=np.zeros((F,N),bool)
        for i in np.nonzero(tau<=nc)[0]: ok[:,i]=rd['R'][:,i,tau[i]]
        k=np.where(ok, nb[None,:], 0)
    else:
        k=np.where(rd['loc_s'], c.d_local, 0)
    k=np.where(rd.get('cap',np.ones(N,bool))[None,:], k, 0).astype(int)
    hit=flt['C']&(k>0)&(flt['Ul'] < 1-nohit(np.broadcast_to(nb,(F,N)), flt['m'], k))
    smix=np.zeros((F,N)); supd=np.zeros((F,N))
    for i in range(N):
        for kv in np.unique(k[:,i]):
            if kv<=0: continue
            sel=k[:,i]==kv
            smix[sel,i]=float(exp_sens(c,nb[i],kv,'mix')); supd[sel,i]=float(exp_sens(c,nb[i],kv,'upd'))
    neg=(k>0)&~hit
    Lmix=np.where(neg,1-smix,1.); Lupd=np.where(neg,1-supd,1.)
    arrived=k>0
    return dict(alert=hit, Lmix=Lmix, Lupd=Lupd, smix=smix, arrived=arrived, det=hit)

def audit_columns(c, rd, flt, i, d):
    tm=rd['aud'][d][:,i]; nb=rd['nblk'][i]
    hit=tm&flt['C'][:,i]&(flt['Ua'][:,i] < 1-nohit(nb, flt['m'][:,i], min(d,nb)))
    sm=float(exp_sens(c,nb,d,'mix')); su=float(exp_sens(c,nb,d,'upd'))
    neg=tm&~hit
    return dict(tm=tm, hit=hit, fmix=np.where(neg,1-sm,1.), fupd=np.where(neg,1-su,1.), sm=sm)

class RoundEval:
    def __init__(s, c, rd, seed, scan_rate=None, conditional=True):
        s.c=c; s.rd=rd; s.rng=np.random.default_rng(seed); s.F=c.M+1
        s.flt=draw_faults(c, rd, s.rng, s.F)
        s.scan=scan_rate if scan_rate is not None else c.scan_rate
        s.rt=rhat_tables(c, rd); s.cond=conditional
        s.loc={}; s.cols={}
        N=c.N; s.N=N
        s.pm=c.gamma+(1-c.gamma)*rd['p'] if c.group>0 else rd['p'].copy()
        s.rbase=s.rt['base']
        s.qhat={d:rd['aud'][d][1:].mean(0) for d in c.depths}
        s.shat={d:np.array([float(exp_sens(c,rd['nblk'][i],d,'mix')) for i in range(N)]) for d in c.depths}
    def L(s, kind):
        if kind not in s.loc: s.loc[kind]=local_evidence(s.c, s.rd, s.flt, kind, s.scan)
        return s.loc[kind]
    def col(s, i, d):
        if (i,d) not in s.cols: s.cols[(i,d)]=audit_columns(s.c, s.rd, s.flt, i, d)
        return s.cols[(i,d)]
    def evidence(s, rows, audits, local):
        Rn=len(rows); N=s.N
        if local:
            Lc=s.L(local); alert=Lc['alert'][rows].copy(); Lmix=Lc['Lmix'][rows].copy(); Lupd=Lc['Lupd'][rows].copy()
            det=Lc['det'][rows].copy()
            if s.cond and local=='inc':
                rh=np.where(s.rd['tstar'][rows]>=0, s.rt[('loc',1)][None,:], s.rt[('loc',0)][None,:])
            else: rh=np.repeat(s.rbase[None,:],Rn,0)
        else:
            alert=np.zeros((Rn,N),bool); Lmix=np.ones((Rn,N)); Lupd=np.ones((Rn,N)); det=np.zeros((Rn,N),bool)
            rh=np.repeat(s.rbase[None,:],Rn,0)
        for (i,d) in audits:
            cc=s.col(i,d)
            alert[:,i]|=cc['hit'][rows]; det[:,i]|=cc['hit'][rows]
            Lmix[:,i]*=cc['fmix'][rows]; Lupd[:,i]*=cc['fupd'][rows]
            if s.cond:
                rh[:,i]=np.where(cc['tm'][rows], s.rt[('aud',d,1)][i], s.rt[('aud',d,0)][i])
        post=posterior(s.c, s.rd, alert, Lmix, Lupd)
        return post, rh, det
    def plan(s, rows, audits, local):
        post,rh,det=s.evidence(rows, audits, local)
        staged=stage_rows(s.rd['w'][None,:]*post*rh, s.rd['size'], s.c.W)
        return staged, det
    def scen_value(s, audits, local):
        rows=np.arange(1,s.F); staged,_=s.plan(rows, audits, local)
        C=s.flt['C'][rows]; dl=s.rd['dlc'][rows]
        return (s.rd['w'][None,:]*(staged&dl&C)).sum(1).mean()
    def true_outcome(s, audits, local):
        rows=np.array([0]); staged,det=s.plan(rows, audits, local)
        dl=share_sim(s.c, s.rd['rid'][0:1], staged, s.rd['size'], s.rd['D'])
        C=s.flt['C'][0:1]; w=s.rd['w'][None,:]
        timely_aud=sum(int(s.col(i,d)['tm'][0]) for (i,d) in audits)
        return dict(wrest=float((w*(staged&dl&C)).sum()), rest=int((staged&dl&C).sum()),
                    staged_bytes=float((staged*s.rd['size'][None,:]).sum()), unnec_bytes=float((staged&~C)[0].dot(s.rd['size'])),
                    det=int(det.sum()), naud=len(audits), timely_aud=timely_aud,
                    audit_bytes=len(audits)*s.c.challenge_bytes+timely_aud*s.c.proof_bytes)
    # ---- audit selection rules ----
    def sloc(s):
        Lc=s.L('inc'); return Lc['smix'][1:].mean(0)
    def index_gain(s, local, depths=None):
        c=s.c; depths=depths or c.depths; w=s.rd['w']; b=s.rd['size']; N=s.N; v=w*s.pm*s.rbase
        G=np.zeros((N,len(depths))); dbest=np.full(N,c.d_fixed)
        sl=s.sloc() if local else np.zeros(N)
        pos=lambda z: np.maximum(0.,z)
        for i in range(N):
            m=np.ones(N,bool); m[i]=False
            OUT=knap_greedy(v,b,c.W,m)
            IN=knap_greedy(v,b,c.W-b[i],m) if b[i]<=c.W else None
            if IN is None: continue
            ci=OUT-IN
            for k,d in enumerate(depths):
                rt=s.rt[('aud',d,1)][i] if s.cond else s.rbase[i]
                we=w[i]*rt; p=s.pm[i]; sm=s.shat[d][i]; q=s.qhat[d][i]*(1-sl[i])
                ps=p*sm; r=p*(1-sm)/(1-ps) if ps<1 else 0.
                G[i,k]=q*(ps*pos(we-ci)+(1-ps)*pos(we*r-ci)-pos(we*p-ci))
        kbest=G.argmax(1); g=G.max(1)
        return g, np.array(depths)[kbest]
    def select(s, name):
        c=s.c; B=c.B; d0=c.d_fixed; top=lambda sc: [int(j) for j in np.argsort(-sc,kind='stable')[:B]]
        if name in ('none','local_full','local_samp','local_inc','oracle'): return []
        if name=='risk': return [(i,d0) for i in top(s.pm)]
        if name=='detect': return [(i,d0) for i in top(s.pm*s.shat[d0]*s.qhat[d0])]
        if name=='rtd': return [(i,d0) for i in top(s.pm*s.shat[d0]*s.qhat[d0]*s.rbase)]
        if name=='L_rtd': return [(i,d0) for i in top(s.pm*s.shat[d0]*s.qhat[d0]*s.rbase*(1-s.sloc()))]
        if name=='ravenI_d64':
            g,db=s.index_gain(False, depths=(d0,))
            idx=[i for i in np.argsort(-g,kind='stable')[:B] if g[i]>1e-12]
            return [(int(i),d0) for i in idx]
        if name in ('ravenI','L_ravenI'):
            g,db=s.index_gain(name.startswith('L_'))
            idx=[i for i in np.argsort(-g,kind='stable')[:B] if g[i]>1e-12]
            return [(int(i),int(db[i])) for i in idx]
        if name in ('ravenS','L_ravenS'):
            local='inc' if name.startswith('L_') else None
            g,db=s.index_gain(local is not None)
            A=[]; cur=s.scen_value(A,local); tol=1e-9
            for _ in range(B):
                best=None; bv=cur
                for i in range(s.N):
                    if any(i==a for a,_ in A): continue
                    val=s.scen_value(A+[(i,int(db[i]))],local)
                    if val>bv+tol: bv=val; best=(i,int(db[i]))
                if best is None: break
                A.append(best); cur=bv
            return A
        raise ValueError(name)
    def oracle(s):
        c=s.c; C=s.flt['C'][0]; w=s.rd['w']; b=s.rd['size']; rid=s.rd['rid'][0:1]
        cand=[i for i in np.argsort(-(w/b)) if C[i] and s.rd['dl_alone'][0,i]]
        st=np.zeros((1,s.N),bool); rem=c.W; best=0.
        for i in cand:
            if b[i]>rem: continue
            st2=st.copy(); st2[0,i]=True
            dl=share_sim(c,rid,st2,b,s.rd['D']); val=float((w*(st2&dl&C[None,:])).sum())
            if val>best+1e-9: st=st2; best=val; rem-=b[i]
        return dict(wrest=best, rest=int((st&share_sim(c,rid,st,b,s.rd['D'])&C[None,:]).sum()), staged_bytes=float((st*b).sum()),
                    unnec_bytes=0., det=0, naud=0, timely_aud=0, audit_bytes=0)
    def run(s, name):
        if name=='oracle': return s.oracle()
        A=s.select(name)
        local={'local_full':'full','local_samp':'samp','local_inc':'inc'}.get(name, 'inc' if name.startswith('L_') else None)
        return s.true_outcome(A, local)

def round_stats(c, rd, ev):
    C=ev.flt['C'][0]; w=rd['w']
    a=rd['aud'][c.d_fixed][1:].astype(float); dl=rd['dlc'][1:].astype(float)
    cs=[]
    for i in range(c.N):
        if a[:,i].std()>0 and dl[:,i].std()>0: cs.append(np.corrcoef(a[:,i],dl[:,i])[0,1])
    return dict(ncorr=int(C.sum()), wcorr=float((w*C).sum()), nrestorable=int((C&rd['dl_alone'][0]).sum()),
                corr_timely_deliv=float(np.mean(cs)) if cs else np.nan)
