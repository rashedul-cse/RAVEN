
import numpy as np
import raven2 as r2
from raven3 import *

REMOTE=['none','risk','detect','rtd','wrtd','drtd','artd','wartd','dwartd','ravenI','ravenI_int','ravenI_c0','ravenI_d64','ravenS']
LOCAL=['loc_full','loc_samp','loc_oracle','loc_P2','loc_P10','loc_P30','loc_fc']
HYBRID=['L_wartd','L_ravenI','L_ravenS']
POLICIES=REMOTE+LOCAL+HYBRID+['oracle']
pos=lambda z: np.maximum(0.,z)

class RoundEval:
    def __init__(s, c, rd, seed, scan_rate=None, rho_est=None, hybrid_local='P10'):
        s.c=c; s.rd=rd; s.F=c.M+1; s.N=c.N
        s.flt=r2.draw_faults(c, rd, np.random.default_rng(seed), s.F)
        s.scan=scan_rate if scan_rate is not None else c.scan_rate
        s.rho_est=rho_est or c.rho_est; s.hyb=hybrid_local
        if c.est_split:
            h=1+c.M//2; s.est=np.arange(1,h); s.scen=np.arange(h,s.F)
        else:
            s.est=np.arange(1,s.F); s.scen=np.arange(1,s.F)
        s.mth, s.wth = theta_mix(c, rd['nblk'])
        s.pm=c.gamma+(1-c.gamma)*rd['p'] if c.group>0 else rd['p'].copy()
        s.base_dl = rd['dl_alone'] if s.rho_est=='alone' else rd['dlc']
        if s.rho_est=='insert': s.base_dl=s._insert_dl()
        s.rbase=s.base_dl[s.est].mean(0)
        s.qhat={d:rd['aud'][d][s.est].mean(0) for d in c.depths}
        s.shat={d:1-nohit(rd['nblk'][:,None], s.mth, np.minimum(d,rd['nblk'])[:,None])@s.wth for d in c.depths}
        s.nh_aud={d:nohit(rd['nblk'][:,None], s.mth, np.minimum(d,rd['nblk'])[:,None]) for d in c.depths}   # (N,G)
        s.loc={}; s.cols={}; s.cond_cache={}
    # ---- delivery estimation by candidate insertion (R3) ----
    def _insert_dl(s):
        c,rd=s.c,s.rd; F=s.F; S0=rd['S0']; out=rd['dlc'].copy()
        for i in np.nonzero(~S0)[0]:
            st=np.repeat(S0[None,:],F,0); st[:,i]=True
            out[:,i]=share_sim(c, rd['rid'], rd['mult'], st, rd['size'], rd['D'])[:,i]
        return out
    def cond_table(s, X):
        """delivery estimate conditioned on a timeliness indicator X (F,N), from estimation rows."""
        dl=s.base_dl[s.est]; x=X[s.est]; b=s.rbase
        nt=x.sum(0); nl=(~x).sum(0)
        return (np.where(nt>0,(dl&x).sum(0)/np.maximum(nt,1),b), np.where(nl>0,(dl&~x).sum(0)/np.maximum(nl,1),b))
    # ---- local evidence ----
    def L(s, kind):
        if kind in s.loc: return s.loc[kind]
        c,rd=s.c,s.rd; F,N=s.F,s.N; nb=rd['nblk']; cap=rd['cap'][None,:]
        blocks=lambda tslots: np.minimum(nb[None,:], np.floor(np.maximum(tslots,0)*c.dt*s.scan/c.blk))
        ts=rd['tstar']; nmsg=0
        if kind=='oracle':
            arr=(ts>=0); kdet=np.where(arr,blocks(ts),0); kneg=kdet; nmsg=1
        elif kind.startswith('P'):
            P=float(kind[1:]); arr=(ts>=0)
            kdet=np.where(arr,blocks(ts),0)
            tP=np.floor(ts*c.dt/P)*P/c.dt; kneg=np.where(arr,blocks(tP),0); nmsg=int(np.floor(c.Tc/P))+1
        elif kind=='fc':
            tf=rd['t_fc'][None,:]; arr=ts>=tf; kdet=np.where(arr,blocks(np.broadcast_to(tf,ts.shape)),0); kneg=kdet; nmsg=1
        elif kind=='full':
            nc=int(c.Tc/c.dt); tau=np.ceil(rd['size']/s.scan/c.dt).astype(int); arr=np.zeros((F,N),bool)
            for i in np.nonzero(tau<=nc)[0]: arr[:,i]=rd['R'][:,i,tau[i]]
            kdet=np.where(arr,nb[None,:],0); kneg=kdet; nmsg=1
        elif kind=='samp':
            arr=rd['loc_s'].copy(); kdet=np.where(arr,np.minimum(c.d_local,nb)[None,:],0); kneg=kdet; nmsg=1
        arr=arr&cap; kdet=np.where(cap,kdet,0).astype(int); kneg=np.where(cap,kneg,0).astype(int)
        hit=s.flt['C']&(kdet>0)&(s.flt['Ul']<1-nohit(np.broadcast_to(nb,(F,N)), s.flt['m'], kdet))
        neg=arr&~hit&(kneg>0)
        nh=np.ones((F,N,len(s.wth)))
        ii,jj=np.nonzero(neg)
        if len(ii): nh[ii,jj,:]=nohit(nb[jj][:,None], s.mth[jj], kneg[ii,jj][:,None])
        # expected detection probability of the local evidence (controller's view, estimation rows)
        sens=1-nohit(nb[None,:,None]*np.ones((1,1,1)), s.mth[None,:,:], kdet[:,:,None])@s.wth   # (F,N)
        ell=np.where(rd['cap'], sens[s.est].mean(0), 0.)
        a1,a0=s.cond_table(arr)
        s.loc[kind]=dict(alert=hit, nh=nh, arr=arr, ell=ell, rho1=a1, rho0=a0, arrp=arr[s.est].mean(0), nmsg=nmsg*int(rd['cap'].sum()))
        return s.loc[kind]
    def col(s, i, d):
        if (i,d) not in s.cols:
            c,rd=s.c,s.rd; tm=rd['aud'][d][:,i]; nb=rd['nblk'][i]
            hit=tm&s.flt['C'][:,i]&(s.flt['Ua'][:,i]<1-nohit(nb, s.flt['m'][:,i], min(d,nb)))
            r1,r0=s.cond_table(rd['aud'][d]); s.cols[(i,d)]=dict(tm=tm, hit=hit, rho1=r1[i], rho0=r0[i])
        return s.cols[(i,d)]
    # ---- posterior with exact mixture likelihood (R1) ----
    def evidence(s, rows, audits, local):
        Rn=len(rows); N=s.N
        if local:
            Lc=s.L(local); alert=Lc['alert'][rows].copy(); nh=Lc['nh'][rows].copy()
            rh=np.where(Lc['arr'][rows], Lc['rho1'][None,:], Lc['rho0'][None,:])
        else:
            alert=np.zeros((Rn,N),bool); nh=np.ones((Rn,N,len(s.wth))); rh=np.repeat(s.rbase[None,:],Rn,0)
        for (i,d) in audits:
            cc=s.col(i,d); tm=cc['tm'][rows]; hit=cc['hit'][rows]
            alert[:,i]|=hit
            negm=tm&~hit
            nh[negm,i,:]*=s.nh_aud[d][i][None,:]
            rh[:,i]=np.where(tm, cc['rho1'], cc['rho0'])
        Lmix=nh@s.wth; Lupd=nh[:,:,-1]
        post=r2.posterior(s.c, s.rd, alert, Lmix, Lupd)
        return post, rh, alert
    def stage(s, post, rh):
        return stage_rows(s.rd['w'][None,:]*post*rh, s.rd['size'], s.c.W)
    def scen_value(s, audits, local):
        rows=s.scen; post,rh,_=s.evidence(rows, audits, local); st=s.stage(post,rh)
        C=s.flt['C'][rows]; dl=s.rd['dlc'][rows]
        return (s.rd['w'][None,:]*(st&dl&C)).sum(1).mean()
    def true_outcome(s, audits, local):
        c,rd=s.c,s.rd; rows=np.array([0]); post,rh,alert=s.evidence(rows, audits, local)
        st=s.stage(post,rh)
        if s.rho_est=='recompute':
            for _ in range(3):
                stm=np.repeat(st,len(s.est),0)
                dS=share_sim(c, rd['rid'][s.est], rd['mult'][s.est], stm, rd['size'], rd['D']).mean(0)
                rh2=rh.copy(); rh2[0,st[0]]=dS[st[0]]
                st2=s.stage(post,rh2)
                if (st2==st).all(): break
                st=st2
        dl=share_sim(c, rd['rid'][0:1], rd['mult'][0:1], st, rd['size'], rd['D'])
        C=s.flt['C'][0:1]; w=rd['w'][None,:]
        timely=sum(int(s.col(i,d)['tm'][0]) for (i,d) in audits)
        tx=dup=0
        for (i,d) in audits:
            a,b_=s.challenge_flood(i); tx+=a; dup+=b_
            rdy=int(rd['ready'][d][0,i])
            if rdy<=int(c.Tc/c.dt):
                a,b_,_=flood(c, rd['Atrue'], rd['inR_true'], [i], rdy, until_rsu=True); tx+=a; dup+=b_
        return dict(wrest=float((w*(st&dl&C)).sum()), rest=int((st&dl&C).sum()), staged_bytes=float((st*rd['size'][None,:]).sum()),
                    unnec_bytes=float((st&~C)[0].dot(rd['size'])), det=int(alert.sum()), naud=len(audits), timely_aud=timely,
                    audit_bytes=len(audits)*c.challenge_bytes+timely*c.proof_bytes, aud_v2v_tx=tx, aud_v2v_dup=dup,
                    depth_mean=float(np.mean([d for _,d in audits])) if audits else np.nan)
    def challenge_flood(s, target):
        """RSUs keep offering the challenge; vehicles in range pick it up and V2V-flood it until the target holds it."""
        A=s.rd['Atrue']; inR=s.rd['inR_true']; nc=A.shape[0]-1; N=s.N
        inf=np.zeros(N,bool); newb=np.zeros(N,bool); tx=dup=0
        for t in range(nc+1):
            newb|=inR[:,t]&~inf; inf|=inR[:,t]
            if inf[target]: return tx,dup
            rec=A[t][newb].sum(0) if newb.any() else np.zeros(N,int)
            tx+=int(newb.sum()); dup+=int(rec[inf].sum())
            nxt=inf|(rec>0); newb=nxt&~inf; inf=nxt
        return tx,dup
    # ---- audit selection ----
    def ellv(s, local): return s.L(local)['ell'] if local else np.zeros(s.N)
    def index(s, variant, local=None):
        c,rd=s.c,s.rd; w=rd['w']; b=rd['size']; N=s.N; v=w*s.pm*s.rbase
        depths=(c.d_fixed,) if variant=='d64' else c.depths
        ell=s.ellv(local); conn_scale=(1-rd['cap']*s.L(local)['arrp']) if local else np.ones(N)
        G=np.zeros((N,len(depths)))
        CT={d:s.cond_table(rd['aud'][d]) for d in depths}
        for i in range(N):
            if b[i]>c.W: continue
            m=np.ones(N,bool); m[i]=False
            ci=0. if variant=='c0' else max(0., knap_greedy(v,b,c.W,m)-knap_greedy(v,b,c.W-b[i],m))
            p=s.pm[i]
            for k,d in enumerate(depths):
                r1,r0=CT[d]; q=s.qhat[d][i]; sm=s.shat[d][i]
                w1,w0,wb=w[i]*r1[i],w[i]*r0[i],w[i]*s.rbase[i]
                ps=p*sm; r=p*(1-sm)/(1-ps) if ps<1 else 0.
                if variant=='c0':      # displacement removed: value of a timely alert alone (detection x weight x deliverability)
                    G[i,k]=q*(1-ell[i])*ps*w1; continue
                gint=q*(1-ell[i])*(ps*pos(w1-ci)+(1-ps)*pos(w1*r-ci)-pos(w1*p-ci))
                gconn=0. if variant=='int' else conn_scale[i]*(q*pos(w1*p-ci)+(1-q)*pos(w0*p-ci)-pos(wb*p-ci))
                G[i,k]=gint+gconn
        kb=G.argmax(1); return G.max(1), np.array(depths)[kb]
    def select(s, name):
        c=s.c; B=c.B; d0=c.d_fixed; w=s.rd['w']; b=s.rd['size']
        top=lambda sc: [int(j) for j in np.argsort(-sc,kind='stable')[:B]]
        def adaptive(weight, local=None):
            ell=s.ellv(local)
            sc=np.stack([s.pm*s.shat[d]*s.qhat[d]*s.rbase*weight*(1-ell) for d in c.depths],1)
            db=np.array(c.depths)[sc.argmax(1)]; return [(i,int(db[i])) for i in top(sc.max(1))]
        if name in ('none','oracle') or name.startswith('loc_'): return []
        if name=='risk': return [(i,d0) for i in top(s.pm)]
        if name=='detect': return [(i,d0) for i in top(s.pm*s.shat[d0]*s.qhat[d0])]
        if name=='rtd': return [(i,d0) for i in top(s.pm*s.shat[d0]*s.qhat[d0]*s.rbase)]
        if name=='wrtd': return [(i,d0) for i in top(w*s.pm*s.shat[d0]*s.qhat[d0]*s.rbase)]
        if name=='drtd': return [(i,d0) for i in top(w*s.pm*s.shat[d0]*s.qhat[d0]*s.rbase/b)]
        if name=='artd': return adaptive(1.)
        if name=='wartd': return adaptive(w)
        if name=='dwartd': return adaptive(w/b)
        if name=='L_wartd': return adaptive(w, s.hyb)
        if name.startswith('ravenI') or name=='L_ravenI':
            variant={'ravenI':'full','L_ravenI':'full','ravenI_int':'int','ravenI_c0':'c0','ravenI_d64':'d64'}[name]
            g,db=s.index(variant, s.hyb if name.startswith('L_') else None)
            return [(int(i),int(db[i])) for i in np.argsort(-g,kind='stable')[:B] if g[i]>1e-12]
        if name in ('ravenS','L_ravenS'):
            local=s.hyb if name.startswith('L_') else None
            g,db=s.index('full', local)
            A=[]; cur=s.scen_value(A,local)
            for _ in range(B):
                best=None; bv=cur
                for i in range(s.N):
                    if any(i==a for a,_ in A): continue
                    val=s.scen_value(A+[(i,int(db[i]))],local)
                    if val>bv+1e-9: bv=val; best=(i,int(db[i]))
                if best is None: break
                A.append(best); cur=bv
            return A
        raise ValueError(name)
    def oracle(s):
        c,rd=s.c,s.rd; C=s.flt['C'][0]; w=rd['w']; b=rd['size']
        cand=[i for i in np.argsort(-(w/b)) if C[i] and rd['dl_alone'][0,i]]
        st=np.zeros((1,s.N),bool); rem=c.W; best=0.
        for i in cand:
            if b[i]>rem: continue
            st2=st.copy(); st2[0,i]=True
            dl=share_sim(c,rd['rid'][0:1],rd['mult'][0:1],st2,b,rd['D']); val=float((w*(st2&dl&C[None,:])).sum())
            if val>best+1e-9: st=st2; best=val; rem-=b[i]
        return dict(wrest=best, rest=int(round(best)) if False else int((st[0]&C).sum()), staged_bytes=float((st*b).sum()), unnec_bytes=0., det=0,
                    naud=0, timely_aud=0, audit_bytes=0, aud_v2v_tx=0, aud_v2v_dup=0, depth_mean=np.nan)
    def run(s, name):
        if name=='oracle': return s.oracle()
        A=s.select(name)
        if name.startswith('loc_'): local=name[4:]
        elif name.startswith('L_'): local=s.hyb
        else: local=None
        o=s.true_outcome(A, local)
        if local: o['local_msgs']=s.L(local)['nmsg']
        return o
    def local_flood_cost(s, kind='P10', nsample=20, rng=None):
        """Mean V2V transmissions per local report (sampled sources and send times on the true contact graph)."""
        rng=rng or np.random.default_rng(0); rd=s.rd; nc=rd['Atrue'].shape[0]-1
        caps=np.nonzero(rd['cap'])[0]
        if len(caps)==0: return np.nan
        P=float(kind[1:]) if kind.startswith('P') else None
        tx=[]
        for _ in range(nsample):
            i=int(rng.choice(caps)); t0=int(rng.integers(0,nc+1)) if P is None else int(rng.integers(0,int(c_tc(s)/P)+1)*P/s.c.dt)
            t0=min(t0,nc); a,_,_=flood(s.c, rd['Atrue'], rd['inR_true'], [i], t0, until_rsu=True); tx.append(a)
        return float(np.mean(tx))

def c_tc(s): return s.c.Tc

def round_stats(c, rd, ev):
    C=ev.flt['C'][0]; w=rd['w']
    a=rd['aud'][c.d_fixed][ev.est].astype(float); dl=ev.base_dl[ev.est].astype(float)
    cs=[np.corrcoef(a[:,i],dl[:,i])[0,1] for i in range(c.N) if a[:,i].std()>0 and dl[:,i].std()>0]
    return dict(ncorr=int(C.sum()), wcorr=float((w*C).sum()), nrestorable=int((C&rd['dl_alone'][0]).sum()),
                corr_timely_deliv=float(np.mean(cs)) if cs else np.nan, ncap=int(rd['cap'].sum()))
