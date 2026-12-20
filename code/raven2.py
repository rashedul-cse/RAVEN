
"""RAVEN simulator v2: network-constrained joint verification and repair scheduling.
Shared RSU downlink capacity (processor sharing), backhaul byte budget, variable bundle sizes,
resumable transfers across RSU contacts, depth-dependent audit delay, exact without-replacement
sampling sensitivity, delivery conditioned on evidence timeliness, service weights,
optional correlated (group update) failures, local sampled / full / incremental scans."""
import numpy as np
from math import lgamma

class Cfg:
    def __init__(s, **kw):
        s.L=3000.; s.block=250.; s.n_rsu=16; s.R_rsu=150.; s.R_v2v=200.
        s.N=60; s.vmin=8.; s.vmax=15.; s.dt=2.; s.T=600.; s.Tc=120.; s.sigma=30.; s.Dmin_after=150.
        s.size_min=500.; s.size_max=2000.          # MB
        s.rsu_rate=50.                              # MB/s per RSU, shared by staged vehicles in range
        s.W=4000.                                   # MB backhaul staging budget per round
        s.blk=1.0                                   # MB per block
        s.read_rate=15.                             # MB/s random block reads for sampled audits
        s.audit_overhead=1.0                        # s: challenge + proof generation + verification
        s.scan_rate=15.                             # MB/s sequential local scan
        s.B=4; s.depths=(16,64,256); s.d_fixed=64; s.d_local=64; s.M=100
        s.pa=0.6; s.pb=8.0
        s.p_update=0.3; s.rho_update=0.2; s.rho_lo=0.002; s.rho_hi=0.02
        s.w_levels=(1.,2.,4.); s.w_probs=(0.6,0.3,0.1)
        s.p_straight=0.5; s.true_p_straight=None; s.speed_noise=0.0
        s.group=0; s.gamma=0.0
        s.proof_bytes=1024; s.challenge_bytes=64
        s.local_frac=1.0                            # share of vehicles able to scan their own caches
        for k,v in kw.items(): setattr(s,k,v)

# ---------- sensitivity (sampling without replacement) ----------
def nohit(n, m, k):
    """P(no damaged block among k drawn without replacement from n blocks, m damaged). Vectorised."""
    n=np.asarray(n,float); m=np.asarray(m,float); k=np.asarray(k,float)
    n,m,k=np.broadcast_arrays(n,m,k)
    out=np.zeros(n.shape)
    ok=(k<=n-m)
    from scipy.special import gammaln
    a=gammaln(n-m+1)-gammaln(n-m-k+1)-gammaln(n+1)+gammaln(n-k+1)
    out[ok]=np.exp(a[ok])
    return out

def theta_grid(c, n=40):
    sp=np.exp(np.linspace(np.log(c.rho_lo),np.log(c.rho_hi),n))
    return sp

def exp_sens(c, nblk, k, kind='mix'):
    """Controller's expected sensitivity for vehicles with nblk blocks and k sampled blocks.
    kind='mix': independent-damage mixture; kind='upd': incomplete-update damage (theta=rho_update)."""
    nblk=np.asarray(nblk,float); k=np.minimum(np.asarray(k,float), nblk)
    mu=np.maximum(1,np.round(c.rho_update*nblk))
    s_upd=1-nohit(nblk,mu,k)
    if kind=='upd': return s_upd
    th=theta_grid(c)
    ms=np.maximum(1,np.round(th[None,:]*np.atleast_1d(nblk)[:,None]))
    s_sp=(1-nohit(np.atleast_1d(nblk)[:,None],ms,np.atleast_1d(k)[:,None]*np.ones_like(ms))).mean(1)
    s_sp=s_sp.reshape(np.shape(nblk)) if np.ndim(nblk) else s_sp[0]
    return c.p_update*s_upd+(1-c.p_update)*s_sp

# ---------- mobility ----------
def init_state(c, rng):
    g=np.arange(0,c.L+1,c.block); ng=len(g)
    horiz=rng.random(c.N)<0.5; lane=g[rng.integers(0,ng,c.N)]; along=rng.uniform(0,c.L,c.N)
    x=np.where(horiz,along,lane); y=np.where(horiz,lane,along)
    sgn=np.where(rng.random(c.N)<0.5,1.,-1.)
    dx=np.where(horiz,sgn,0.); dy=np.where(horiz,0.,sgn)
    v=rng.uniform(c.vmin,c.vmax,c.N)
    rsu=np.stack([g[rng.integers(1,ng-1,c.n_rsu)],g[rng.integers(1,ng-1,c.n_rsu)]],1).astype(float)
    return dict(x=x,y=y,dx=dx,dy=dy,v=v,rsu=rsu)

def futures(c, st, F, rng, p_straight, speed_noise):
    S=int(c.T/c.dt); b=c.block
    x=np.repeat(st['x'][None],F,0).copy(); y=np.repeat(st['y'][None],F,0).copy()
    dx=np.repeat(st['dx'][None],F,0).copy(); dy=np.repeat(st['dy'][None],F,0).copy()
    v=st['v'][None]*np.clip(1+speed_noise*rng.standard_normal((F,c.N)),0.5,1.5)
    pos=np.empty((F,c.N,S+1,2),np.float32); pos[:,:,0,0]=x; pos[:,:,0,1]=y
    inb=lambda X,Y,DX,DY: ((X+DX*b)>-1)&((X+DX*b)<c.L+1)&((Y+DY*b)>-1)&((Y+DY*b)<c.L+1)
    for t in range(1,S+1):
        step=v*c.dt
        cur=np.where(dx!=0,x,y); dirn=np.where(dx!=0,dx,dy)
        nxt=np.where(dirn>0,np.floor(cur/b+1e-9)*b+b,np.ceil(cur/b-1e-9)*b-b)
        dist=np.abs(nxt-cur); cross=step>=dist
        newc=cur+dirn*np.minimum(step,dist)
        x=np.where(dx!=0,newc,x); y=np.where(dy!=0,newc,y); left=step-dist
        if cross.any():
            u=rng.random(cross.shape)
            cand=[(dx,dy),(-dy,dx),(dy,-dx),(-dx,-dy)]
            pref=np.where(u<p_straight,0,np.where(u<p_straight+(1-p_straight)/2,1,2))
            ndx=np.zeros_like(dx); ndy=np.zeros_like(dy); done=np.zeros(dx.shape,bool)
            for k in range(3):
                sel=(pref==k)&~done; cx,cy=cand[k]; okk=sel&inb(x,y,cx,cy)
                ndx=np.where(okk,cx,ndx); ndy=np.where(okk,cy,ndy); done|=okk
            for k in range(4):
                cx,cy=cand[k]; okk=~done&inb(x,y,cx,cy)
                ndx=np.where(okk,cx,ndx); ndy=np.where(okk,cy,ndy); done|=okk
            dx=np.where(cross,ndx,dx); dy=np.where(cross,ndy,dy)
            x=np.where(cross,x+dx*left,x); y=np.where(cross,y+dy*left,y)
            x=np.clip(x,0,c.L); y=np.clip(y,0,c.L)
        pos[:,:,t,0]=x; pos[:,:,t,1]=y
    return pos

# ---------- contacts ----------
def contacts(c, st, pos):
    F,N,S1,_=pos.shape; rsu=st['rsu']
    d2=((pos[:,:,:,None,:]-rsu[None,None,None].astype(np.float32))**2).sum(-1)
    near=d2.argmin(-1); rid=np.where(d2.min(-1)<c.R_rsu**2, near, -1).astype(np.int16)
    inR=rid>=0
    nc=int(c.Tc/c.dt); P=pos[:,:,:nc+1]
    R=np.zeros((F,N,nc+1),bool); R[:,:,nc]=inR[:,:,nc]
    for t in range(nc-1,-1,-1):
        A=(((P[:,:,None,t,:]-P[:,None,:,t,:])**2).sum(-1)<c.R_v2v**2).astype(np.uint8)
        base=inR[:,:,t]|R[:,:,t+1]
        R[:,:,t]=base|(np.einsum('fij,fj->fi',A,base.astype(np.uint8))>0)
    Fw=np.zeros((F,N,nc+1),bool); Fw[:,:,0]=inR[:,:,0]
    for t in range(1,nc+1):
        A=(((P[:,:,None,t,:]-P[:,None,:,t,:])**2).sum(-1)<c.R_v2v**2).astype(np.uint8)
        base=inR[:,:,t]|Fw[:,:,t-1]
        Fw[:,:,t]=base|(np.einsum('fij,fj->fi',A,base.astype(np.uint8))>0)
    return rid, R, Fw

def share_sim(c, rid, staged, size, D):
    """Processor-sharing delivery of staged bundles (resumable across RSU contacts).
    rid: (F,N,S+1); staged: (F,N) bool; returns delivered (F,N) bool."""
    F,N,_=rid.shape; s0=int((c.Tc+c.sigma)/c.dt); Dst=(D/c.dt).astype(int)
    rem=np.where(staged, size[None,:], 0.).astype(float); done=np.zeros((F,N),bool)
    cap=c.rsu_rate*c.dt; fidx=np.repeat(np.arange(F)[:,None],N,1)
    for t in range(s0, int(Dst.max())+1):
        r=rid[:,:,t].astype(int)
        act=staged&~done&(r>=0)&(t<=Dst[None,:])
        if not act.any(): continue
        cnt=np.zeros((F,c.n_rsu)); np.add.at(cnt,(fidx[act],r[act]),1)
        share=np.zeros((F,N)); share[act]=cap/cnt[fidx[act],r[act]]
        rem=rem-share
        newly=act&(rem<=1e-9); done|=newly
    return done

def knap_greedy(v, b, Wb, mask=None):
    """Greedy-by-density 0/1 knapsack value (with best-single-item safeguard). v,b: (N,)"""
    v=np.where(v>0,v,0.); order=np.argsort(-(v/b),kind='stable'); rem=Wb; val=0.
    for j in order:
        if mask is not None and not mask[j]: continue
        if v[j]<=0: break
        if b[j]<=rem: rem-=b[j]; val+=v[j]
    single=max([v[j] for j in range(len(v)) if b[j]<=Wb and (mask is None or mask[j])]+[0.])
    return max(val,single)

def stage_rows(score, b, Wb):
    """Row-wise greedy-by-density staging under byte budget. score (R,N) >=0 -> staged (R,N) bool."""
    Rn,N=score.shape
    dens=score/b[None,:]; order=np.argsort(-dens,axis=1,kind='stable')
    rem=np.full(Rn,Wb); staged=np.zeros((Rn,N),bool); rows=np.arange(Rn)
    for k in range(N):
        j=order[:,k]; bj=b[j]; sj=score[rows,j]
        take=(sj>0)&(bj<=rem)
        staged[rows[take],j[take]]=True; rem=rem-np.where(take,bj,0.)
    return staged

def round_data(c, rng):
    st=init_state(c, rng)
    pm=futures(c, st, c.M, rng, c.p_straight, 0.0)
    pt=futures(c, st, 1, rng, c.true_p_straight if c.true_p_straight is not None else c.p_straight, c.speed_noise)
    pos=np.concatenate([pt,pm],0); del pm, pt
    rid,R,Fw=contacts(c, st, pos); del pos
    nc=int(c.Tc/c.dt); F=c.M+1
    size=rng.uniform(c.size_min,c.size_max,c.N); nblk=np.round(size/c.blk)
    D=rng.uniform(c.Tc+c.sigma+c.Dmin_after,c.T,c.N)
    p=np.clip(rng.beta(c.pa,c.pb,c.N),0.005,0.6)
    w=rng.choice(np.array(c.w_levels),c.N,p=np.array(c.w_probs))
    perm=rng.permutation(c.N); grp=np.empty(c.N,int); grp[perm]=np.arange(c.N)//c.group if c.group>0 else np.arange(c.N)
    first=np.where(Fw.any(-1),Fw.argmax(-1),10**6)
    aud={}
    for d in c.depths:
        delay=c.audit_overhead+d*c.blk/c.read_rate; stp=int(np.ceil(delay/c.dt))
        ready=first+stp; a=np.zeros((F,c.N),bool); ok=ready<=nc; fi,ni=np.nonzero(ok)
        a[fi,ni]=R[fi,ni,ready[fi,ni]]; aud[d]=a
    # local sampled self-check (d_local blocks, no challenge needed)
    stp=int(np.ceil(c.d_local*c.blk/c.read_rate/c.dt)); loc_s=R[:,:,stp] if stp<=nc else np.zeros((F,c.N),bool)
    # latest slot from which a report still reaches an RSU by Tc (R_t is decreasing in t)
    anyR=R.any(-1); tstar=np.where(anyR, nc-np.argmax(R[:,:,::-1],axis=-1), -1)
    # alone (no contention) resumable deliverability
    s0=int((c.Tc+c.sigma)/c.dt); Dst=(D/c.dt).astype(int)
    tt=np.arange(rid.shape[2]); win=(tt[None,:]>=s0)&(tt[None,:]<=Dst[:,None])   # (N,S+1)
    bytes_alone=((rid>=0)&win[None]).sum(-1)*c.rsu_rate*c.dt
    dl_alone=bytes_alone>=size[None,:]
    # no-evidence staging plan S0 (prior * alone-deliverability) and contention-aware deliverability vs S0
    rA=dl_alone[1:].mean(0); pmarg=c.gamma+(1-c.gamma)*p if c.group>0 else p
    S0=stage_rows((w*pmarg*rA)[None,:], size, c.W)[0]
    stS0=np.repeat(S0[None,:],F,0); dS0=share_sim(c, rid, stS0, size, D)
    # outsider i competes with active S0 members: share = cap/(1+#active S0 at same RSU)
    # approximate S0 activity by S0 members in range and not yet delivered (use dS0 completion time ~ ignore: assume active until D)
    cnt=np.zeros((F,c.n_rsu,rid.shape[2]),np.int16)
    fI,iI,tI=np.nonzero((rid>=0)&stS0[:,:,None]&win[None])
    np.add.at(cnt,(fI,rid[fI,iI,tI].astype(int),tI),1)
    rr=np.clip(rid.astype(int),0,None)
    oth=np.take_along_axis(cnt, rr.transpose(0,2,1).reshape(F,-1)[:,None,:].repeat(1,1), axis=1) if False else None
    occ=cnt[np.arange(F)[:,None,None], rr, np.arange(rid.shape[2])[None,None,:]]   # (F,N,S+1) S0 count at own RSU
    share=np.where((rid>=0)&win[None], c.rsu_rate*c.dt/(1+occ-(stS0[:,:,None]&(rid>=0)&win[None]).astype(int)), 0.)
    dl_out=share.sum(-1)>=size[None,:]
    dlc=np.where(stS0, dS0, dl_out)
    cap=rng.random(c.N)<c.local_frac          # drawn last: earlier draws are unchanged
    return dict(rid=rid, R=R, tstar=tstar, aud=aud, loc_s=loc_s, size=size, nblk=nblk, D=D, p=p, w=w, grp=grp,
                dl_alone=dl_alone, dlc=dlc, S0=S0, cap=cap)

# ---------- faults, evidence, posteriors ----------
def draw_faults(c, rd, rng, F):
    """Row 0 (true future) is drawn first, so it is identical whatever the number of scenario rows."""
    N=c.N; p=rd['p']; grp=rd['grp']; G=grp.max()+1
    def block(n):
        U=(rng.random((n,G))<c.gamma) if c.group>0 else np.zeros((n,G),bool)
        Ug=U[:,grp]; Cind=rng.random((n,N))<p; C=Ug|Cind
        upd=Ug|(rng.random((n,N))<c.p_update)
        th=np.where(upd,c.rho_update,np.exp(rng.uniform(np.log(c.rho_lo),np.log(c.rho_hi),(n,N))))
        m=np.maximum(1,np.round(th*rd['nblk'][None,:]))
        return C, m, rng.random((n,N)), rng.random((n,N)), U
    a=block(1); b=block(F-1)
    C,m,Ua,Ul,U=[np.concatenate([x,y],0) for x,y in zip(a,b)]
    return dict(C=C, m=m, Ua=Ua, Ul=Ul, U=U)

def posterior(c, rd, alert, Lmix, Lupd):
    """alert (R,N) bool; Lmix/Lupd (R,N): P(no detection | damaged, type) over the evidence pieces (1 = none)."""
    p=rd['p']
    def pind(): return np.where(alert,1.0,p*Lmix/(p*Lmix+(1-p)))
    if c.group<=0 or c.gamma<=0: return pind()
    grp=rd['grp']; G=grp.max()+1
    l1=np.where(alert, np.log(np.clip(1-Lupd,1e-300,1)), np.log(np.clip(Lupd,1e-300,1)))
    l0=np.where(alert, np.log(np.clip(p*(1-Lmix),1e-300,1)), np.log(p*Lmix+(1-p)))
    S1=np.zeros((alert.shape[0],G)); S0=np.zeros_like(S1)
    np.add.at(S1,(slice(None),grp),l1); np.add.at(S0,(slice(None),grp),l0)
    a=np.log(c.gamma)+S1; b=np.log(1-c.gamma)+S0; mx=np.maximum(a,b)
    pU=np.exp(a-mx)/(np.exp(a-mx)+np.exp(b-mx))
    pUi=pU[:,grp]
    return pUi+(1-pUi)*pind()

def evidence(c, rd, flt, rows, audits, use_local, scan_rate, local_kind='inc'):
    """Build alert/likelihood arrays for given scenario rows. audits: list of (i,d)."""
    Rn=len(rows); N=c.N; C=flt['C'][rows]; m=flt['m'][rows]; nb=rd['nblk']
    alert=np.zeros((Rn,N),bool); Lmix=np.ones((Rn,N)); Lupd=np.ones((Rn,N)); det=np.zeros((Rn,N),bool)
    if use_local:
        if local_kind=='inc':
            ts=rd['tstar'][rows]; k=np.where(ts>=0, np.minimum(nb[None,:], np.floor(ts*c.dt*scan_rate/c.blk)), 0)
        elif local_kind=='full':
            nc=int(c.Tc/c.dt); tau=np.ceil(rd['size']/scan_rate/c.dt).astype(int)
            ok=np.zeros((Rn,N),bool)
            for i in np.nonzero(tau<=nc)[0]: ok[:,i]=rd['R'][rows,i,tau[i]]
            k=np.where(ok, nb[None,:], 0)
        else:  # sampled
            k=np.where(rd['loc_s'][rows], c.d_local, 0)
        hit=C&(k>0)&(flt['Ul'][rows] < 1-nohit(nb[None,:]*np.ones((Rn,1)), m, k))
        alert|=hit; det|=hit
        neg=(k>0)&~hit
        Lmix=np.where(neg, Lmix*(1-exp_sens_cache(c,rd,k,'mix')), Lmix)
        Lupd=np.where(neg, Lupd*(1-exp_sens_cache(c,rd,k,'upd')), Lupd)
    for (i,d) in audits:
        tm=rd['aud'][d][rows,i]
        hit=tm&C[:,i]&(flt['Ua'][rows,i] < 1-nohit(nb[i], m[:,i], min(d,nb[i])))
        alert[:,i]|=hit; det[:,i]|=hit
        neg=tm&~hit
        Lmix[:,i]=np.where(neg, Lmix[:,i]*(1-ES(c,rd,i,d,'mix')), Lmix[:,i])
        Lupd[:,i]=np.where(neg, Lupd[:,i]*(1-ES(c,rd,i,d,'upd')), Lupd[:,i])
    return alert, Lmix, Lupd, det

_ES={}
def ES(c, rd, i, d, kind):
    key=(id(rd),i,int(d),kind)
    if key not in _ES: _ES[key]=float(exp_sens(c, rd['nblk'][i], d, kind))
    return _ES[key]
def exp_sens_cache(c, rd, k, kind):
    # k (R,N) integer blocks; evaluate per unique (i,k)
    out=np.zeros(k.shape)
    nb=rd['nblk']
    for i in range(k.shape[1]):
        ks=k[:,i]; u=np.unique(ks)
        for kv in u:
            if kv<=0: continue
            out[ks==kv,i]=ES(c,rd,i,int(kv),kind)
    return out

def cond_rhat(rd, rows, audits, use_local):
    """Delivery probability conditioned on observed timeliness (R5.2): per row and replica."""
    dl=rd['dlc'][1:]; Rn=len(rows); N=dl.shape[1]
    base=dl.mean(0); rh=np.repeat(base[None,:],Rn,0)
    return rh, base

def plan_and_reward(c, rd, flt, rows, audits, use_local, scan_rate, deliver, local_kind='inc', rcache=None):
    alert,Lmix,Lupd,det=evidence(c, rd, flt, rows, audits, use_local, scan_rate, local_kind)
    post=posterior(c, rd, alert, Lmix, Lupd)
    rh=rhat_given_evidence(c, rd, rows, audits, use_local, local_kind, scan_rate, rcache)
    staged=stage_rows(rd['w'][None,:]*post*rh, rd['size'], c.W)
    dl=deliver(staged)
    C=flt['C'][rows]
    return dict(wrest=(rd['w'][None,:]*(staged&dl&C)).sum(1), rest=(staged&dl&C).sum(1),
                staged_bytes=(staged*rd['size'][None,:]).sum(1), unnec_bytes=(staged&~C)*rd['size'][None,:],
                det=det.sum(1), staged=staged)

def rhat_tables(c, rd):
    """Conditional delivery estimates from model futures: given audit timely/late per depth, local report timely/late."""
    dl=rd['dlc'][1:]; base=dl.mean(0); out={'base':base}
    for d in c.depths:
        a=rd['aud'][d][1:]
        nt=a.sum(0); nl=(~a).sum(0)
        out[('aud',d,1)]=np.where(nt>0,(dl&a).sum(0)/np.maximum(nt,1),base)
        out[('aud',d,0)]=np.where(nl>0,(dl&~a).sum(0)/np.maximum(nl,1),base)
    a=rd['tstar'][1:]>=0
    out[('loc',1)]=np.where(a.sum(0)>0,(dl&a).sum(0)/np.maximum(a.sum(0),1),base)
    out[('loc',0)]=np.where((~a).sum(0)>0,(dl&~a).sum(0)/np.maximum((~a).sum(0),1),base)
    return out

def rhat_given_evidence(c, rd, rows, audits, use_local, local_kind, scan_rate, rt):
    if rt is None or not c.__dict__.get('conditional_delivery', True):
        return np.repeat(rd['dlc'][1:].mean(0)[None,:],len(rows),0)
    Rn=len(rows); rh=np.repeat(rt['base'][None,:],Rn,0)
    if use_local and local_kind=='inc':
        a=rd['tstar'][rows]>=0
        rh=np.where(a, rt[('loc',1)][None,:], rt[('loc',0)][None,:])
    for (i,d) in audits:
        tm=rd['aud'][d][rows,i]
        rh[:,i]=np.where(tm, rt[('aud',d,1)][i], rt[('aud',d,0)][i])
    return rh
