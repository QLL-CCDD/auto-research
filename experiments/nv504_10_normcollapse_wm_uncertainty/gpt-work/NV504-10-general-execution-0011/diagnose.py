from world import *
from collections import defaultdict
def gauge(w,u):
    g=u.unflatten(-1,(-1,8 if w.kind=='sim' else w.l))
    c=g-g.mean(-1,True)
    return (c if w.kind=='sim' else F.normalize(c,dim=-1)).flatten(-2)
def statistics(w,u,p):
    g=u.unflatten(-1,(-1,8 if w.kind=='sim' else w.l))
    c=g-g.mean(-1,True);sd=c.square().mean(-1,True).sqrt()
    v=g-g.mean(0,True);vc=v-v.mean(-1,True)
    eye=T.eye(g.shape[-1],device=g.device)
    if w.kind=='sim':
        q=p.reshape_as(g)
        J=T.diag_embed(q)-q.unsqueeze(-1)*q.unsqueeze(-2)
        equiv=(q.log()-q.log().mean(-1,True)-c).abs().amax((0,2,3))
        top=q.argmax(-1)
        same=(top==top[:1]).all(0)
        sat=(q.amax(-1)>.95).all(0)
    else:
        eps=w.norm.eps
        r=(sd.square()+eps).rsqrt()
        J=(eye-1/w.l-c.unsqueeze(-1)*c.unsqueeze(-2)*r.square().unsqueeze(-1)/w.l)*r.unsqueeze(-1)*w.norm.weight[:,None]
        equiv=(p-(F.normalize(c,dim=-1)*w.l**.5).flatten(-2)).abs().amax((0,2))
        sat=same=T.zeros(g.shape[1:3],dtype=T.bool,device=g.device)
    # Exact spectral norms per member and group, batched CPU LAPACK for small matrices.
    spec=np.linalg.svd(J.cpu().numpy(),compute_uv=False)[...,0]
    jv=(J@v.unsqueeze(-1)).squeeze(-1)
    plus=w.proj((g+.005*v).flatten(-2));minus=w.proj((g-.005*v).flatten(-2))
    def norm(a):return a.flatten(2).norm(dim=-1)
    u0=norm(v).clamp_min(1e-10)
    total=var(p).sqrt()/var(u).sqrt().clamp_min(1e-10)
    out=dict(raw=var(u),post=var(p),gf=var(gauge(w,u)),shift=var(g.mean(-1)),centered=var(c.flatten(-2)),
             sd=sd.mean((2,3)).T,amplitude=var(sd.squeeze(-1)),equiv=equiv,
             translation=(w.proj((g+1.25).flatten(-2))-p).abs().amax((0,2)),
             jv=(norm(jv)/u0).T,fd=(norm((plus-minus)/.01)/u0).T,secant=total,
             same_sat=(sat&same).float().mean(-1),different_sat=(sat&~same).float().mean(-1),
             spectral=tensor(spec.mean(-1).T,u.device),spectral_max=tensor(spec.max(-1).T,u.device))
    assert (out['raw']-out['centered']-out['shift']).abs().max()<.001
    return out
@T.no_grad()
def rollout(w,D,mode):
    obs,a=D.obs.flatten(0,1),D.act.flatten(0,1)
    z=w.encode(obs[:,0]);out=defaultdict(list)
    for h in range(15):
        u,p,r,d=w.step(z,a[:,h] if z.ndim==2 else a[:,h].expand(K,-1,-1))
        mean=p.mean(0)
        y=obs[:,h+1];enc=w.encode(y)
        decoded=w.read(w.scale(mean));base=w.read(w.scale(enc))
        x=dict(err=(decoded-y).square().mean(-1),raw_mse=((decoded-y)*D.sd).square().mean(-1),
               floor=(base-y).square().mean(-1),latent=(mean-enc).square().mean(-1),
               z=mean,reward=r.mean(0)*D.rsd+D.rmu,done=d.sigmoid().mean(0),
               mobile=(r*D.rsd+D.rmu+.99*(1-d.sigmoid())*100*w.value(w.scale(p)).squeeze(-1)).std(0,unbiased=False))
        if w.kind!='state':x.update(statistics(w,u,p))
        else:x['post']=var(p)
        for k,v in x.items():out[k].append(v)
        z=mean if mode=='mopo' else p
    return {k:T.stack(v,1).unflatten(0,(-1,4)) for k,v in out.items()}

def cpu(d):return {k:v.detach().cpu().numpy() for k,v in d.items()}
def ratio(d,D):
    sd=d['sd'];ratio=T.zeros_like(sd)
    for f in range(3):
        tr=T.as_tensor(D.fold!=f,device=D.dev)
        mask=D.valid[tr,0]
        den=(sd[tr,0]*mask[...,None]).sum(0)/mask.sum(0).clamp_min(1)[:,None]
        ratio[~tr]=sd[~tr]/den.clamp_min(1e-8)
    d['sd_id_ratio']=ratio
def ci(x):
    return [float(x[0]),*np.percentile(x[1:],[2.5,97.5]).tolist()] if np.isfinite(x).all() else [float(x[0]) if np.isfinite(x[0]) else None,None,None]
def draws(n,B=500):
    return np.vstack([np.ones(n),np.random.default_rng(2727).multinomial(n,np.ones(n)/n,B)])
def peaks(z,err,weight):
    curves=weight@z/weight.sum(1,keepdims=True)
    h=curves[:,1:-1].argmax(1)+1
    pv=curves[np.arange(len(h)),h]
    e=weight@err/weight.sum(1,keepdims=True)
    left=ci(pv-curves[:,0]);right=ci(pv-curves[:,-1])
    return dict(peak=int(h[0]+1),hist=np.bincount(h[1:]+1,minlength=16).tolist(),left=left,right=right,
                clear=bool(left[0]>0 and right[0]>0 and left[1]>0 and right[1]>0),
                monotone=bool((np.diff(e[0])>=0).all() and e[0,-1]>e[0,0]),
                adjacent_ci=[ci(v) for v in np.diff(e,axis=1).T],
                peak_frequency=float((h[1:]==h[0]).mean()),growth=ci(e[:,-1]-e[:,0]),
                error_diff=np.diff(e[0]).tolist(),reverse_steps=(np.where(np.diff(e[0])<0)[0]+2).tolist())
def weighted_ranks(x,W):
    order=np.argsort(x)
    first,inv=np.unique(x[order],return_index=True,return_inverse=True)[1:]
    group=np.add.reduceat(W[:,order],first,axis=1)
    return (group.cumsum(1)-.5*group)[:,inv.reshape(-1)][:,np.argsort(order)]
def corr(x,y,W):
    a,b=[weighted_ranks(z,W)-W.sum(1,keepdims=True)*.5 for z in [x,y]]
    with np.errstate(invalid='ignore',divide='ignore'):
        return (W*a*b).sum(1)/np.sqrt((W*a*a).sum(1)*(W*b*b).sum(1))
def auc(x,y,W):
    R=weighted_ranks(x,W)
    p=W@y
    with np.errstate(invalid='ignore',divide='ignore'):
        return ((R*W)@y-.5*p*p)/(p*(W.sum(1)-p))
def long_metrics(scores,err,valid,k,h,high=None,nll=None):
    good=valid[:,k,h]&valid[:,0,h]
    n=int(good.sum())
    if n<5:return dict(n=n,unresolved=True)
    W=draws(n);WW=np.tile(W,2)
    def take(x):return x[good,k,h]
    def pool(x):return np.r_[x[good,0,h],take(x)]
    label=np.repeat([0.,1.],n)
    out={'n':n};allm={}
    for name,x in scores.items():
        m=dict(rho=corr(take(x),take(err),W),ood=auc(pool(x),label,WW))
        if high is not None:
            m.update(high=auc(take(x),take(high).astype(float),W),nll=W@take(nll[name])/n)
        out[name]={a:ci(b) for a,b in m.items()}
        allm[name]=m
    for l,r in [('gf','post'),('gf','raw')]+[('iso',r) for r in scores if r!='iso']:
        if l in scores and r in scores:
            out[l+'-'+r]={a:ci(allm[l][a]-allm[r][a]) for a in allm[l]}
    return out
def summarize(raw,D):
    d=cpu(raw);valid=D.log[...,0].astype(bool)
    out={}
    for k in range(4):
        fixed=valid[:,k].all(-1)
        n=int(fixed.sum())
        x=dict(n=valid[:,k].sum(0).tolist(),fixed=n,terminal=D.log[:,k,:,1:3].sum(0).tolist())
        for a in ('err','raw_mse','floor','latent','post','raw','shift','gf','centered','amplitude','sd','sd_id_ratio','jv','fd','spectral','spectral_max','secant','same_sat','different_sat','translation','equiv'):
            z=d[a][:,k]
            if z.ndim==3:z=z.mean(-1)
            x[a]=[(float(z[mask,h].mean()) if mask.any() else None) for h,mask in enumerate(valid[:,k].T)]
            if n:x['fixed_'+a]=z[fixed].mean(0).tolist()
        if n>=5:x.update(peaks(d['post'][fixed,k],d['err'][fixed,k],draws(n)))
        if min(x['n'])>=5:
            # Available-case sensitivity keeps all observed trajectories at each step.
            W=draws(len(fixed));mask=valid[:,k]
            denom=W@mask
            if denom.min()>0:
                e=(W@(d['err'][:,k]*mask))/denom
                z=(W@(d['post'][:,k]*mask))/denom
                peak=z[:,1:-1].max(1)
                x['available']=dict(left=ci(peak-z[:,0]),right=ci(peak-z[:,-1]),growth=ci(e[:,-1]-e[:,0]),
                    reverse=(np.flatnonzero(np.diff(e[0])<0)+2).tolist())
        if k:
            for h in [9,14]:x[str(h+1)]=long_metrics({a:d[a] for a in ['post','raw','gf']},d['err'],valid,k,h)
        out[['id','small','large','random'][k]]=x
    return out
def gates(results):
    rows=[]
    for key,res in results.items():
        if key.endswith('/state'):continue
        for mode in ('mopo','pets'):
          for k in ('small','large'):
            x=res[mode][k]
            for h in ('10','15'):
                m=x[h]
                if 'gf-post' not in m or 'growth' not in x:return dict(stop=True,reason='insufficient paired denominator')
                rho,auc0=m['gf-post']['rho'],m['gf-post']['ood']
                poll=m['gf-raw']['ood']
                if None in rho+auc0+poll:return dict(stop=True,reason='unresolved interval')
                rows.append(dict(group=key,mode=mode,shift=k,monotone=x["monotone"],reverse=x["reverse_steps"],h=h,clear=x['clear'],growth=x['growth'],
                      veto=not x['clear'] and rho[0]<.10 and auc0[0]<.05,
                      pass_point=x['monotone'] and x['growth'][1]>0 and (x['clear'] or (rho[0]>=.12 and auc0[0]>=.06)),
                      excludes=not x['clear'] and (rho[2]<.12 or auc0[2]<.06),
                      poll_upper=poll[2],poll_pass=poll[0]>=.05 and poll[1]>0))
    sim=[x for x in rows if x['group'].endswith('/sim')]
    flags=dict(double_veto=all(x['veto'] for x in rows),
               pollution_excluded=all(x['poll_upper']<.05 for x in sim),
               no_qualifying_projection=any(all(x['excludes'] for x in rows if x['group'].endswith('/'+kind)) for kind in ['sim','ln']))
    groups={(x['group'],x['shift'],x['h'],x['mode']):x for x in rows}
    fork=[]
    for (g,k,h,mode),x in groups.items():
        if mode!='mopo':continue
        y=groups[g,k,h,'pets']
        diff=[a for a in ('clear','monotone','pass_point','veto','poll_pass') if x[a]!=y[a]]
        if diff:fork.append([g,k,h,diff])
    return dict(rows=rows,flags=flags,propagation_forks=fork,stop=any(flags.values()))
