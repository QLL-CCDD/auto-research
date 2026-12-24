from calibration import *
import copy
LAM=[.1,1.]
class Actor(nn.Module):
    def __init__(self,w,D):
        super().__init__()
        self.pi=net(w.l+4,D.m).to(D.dev)
    def forward(self,x,h,cu,iso,live):
        aug=T.stack([T.full_like(live,h/15),T.log1p(cu),T.log1p(iso),live],-1)
        return self.pi(cat(x,aug)).tanh()
def initial(w,D,seed):
    T.manual_seed(seed)
    a=Actor(w,D)
    opt=T.optim.Adam(a.parameters(),lr=.002)
    def prior_loss():
        i=D.idx(512)
        z=w.scale(w.encode(D.x[i]));zero=T.zeros(len(i),device=D.dev)
        v=F.mse_loss(a(z,0,zero,zero,zero+1),D.a[i])
        return v
    ck.fit('prior',[a],opt,2 if D.quick else 1500,prior_loss)
    return frozen(a)
def imagine(w,D,actor,prior,prop,params,name,H,lam,i):
    z=w.encode(D.x[i]);pets=z.expand(K,-1,-1)
    cu=iso=ret=dev=T.zeros(len(i),device=D.dev)
    live=cu+1;penalty=[];score=[]
    for h in range(H):
        a=actor(w.scale(z),h,cu,iso,live)
        anchor=prior(w.scale(z),h,cu,iso,live)
        dev=dev+live*(a-anchor).square().mean(-1)
        u,p,r,d=w.step(z,a)
        z=p.mean(0)
        ret=ret+.99**h*live*(D.rsd*r.mean(0)+D.rmu)
        sig=var(p)
        if w.kind!='state':
            gf=var(gauge(w,u))
            cu=cu+gf
            scale=u.unflatten(-1,(-1,8 if w.kind=='sim' else w.l)).std(-1,unbiased=False).mean((0,2))
            iso=prop(w.scale(z),a,h,gf,scale,iso)
            if name in ('pets','pets_gf'):
                pu,pets,_,_=w.step(pets,a.expand(K,-1,-1))
                sig=var(pets) if name=='pets' else var(gauge(w,pu))
            elif name=='mobile':
                sig=(r*D.rsd+D.rmu+.99*(1-d.sigmoid())*100*w.value(w.scale(p)).squeeze(-1)).std(0,unbiased=False)
            else:sig=dict(post=sig,raw=var(u),gf=gf,cum=cu,iso=iso)[name]
        scale=calibrated(sig,tuple(v[h] for v in params[name]))
        # One terminal trajectory risk charge. Never sum a cumulative score twice.
        penalty.append(live*lam*scale.sqrt()*(h==H-1))
        score.append(scale)
        live=live*(1-d.sigmoid().mean(0))
    tail=.99**H*live*100*w.value(w.scale(z)).squeeze(-1)
    risk=T.stack(penalty,-1)
    utility=ret+tail-15*dev-risk.sum(-1)
    return utility,T.stack(score,-1),risk
def optimize(w,D,base,prop,params,name,H,seed):
    candidates=[];logs=[]
    for lam in LAM:
        T.manual_seed(seed+290)
        a=copy.deepcopy(base).requires_grad_(True)
        opt=T.optim.Adam(a.parameters(),lr=.00025)
        def actor_loss():
            i=D.idx(300//H)
            utility,_,_=imagine(w,D,a,base,prop,params,name,H,lam,i)
            loss=-utility.mean()
            return loss
        ck.fit(f'{H}/{name}/{lam}',[a],opt,2 if D.quick else 60,actor_loss,clip=True)
        with T.no_grad():
            # Common ID-only validation rule, independent of candidate lambda and true return.
            idx=D.idx(1500//H)
            utility,scale,risk=imagine(w,D,a,base,prop,params,name,H,lam,idx)
            validation=utility+risk.sum(-1)-risk.sum(-1)*.5/lam
            assert T.isfinite(validation).all()
            logs.append(dict(lam=lam,validation=validation.mean().item(),scale=scale.mean(0).tolist(),
                       penalty=risk.mean(0).tolist(),total=risk.sum(-1).mean().item(),sha=digest(a)))
            candidates.append(frozen(a))
    j=int(np.argmax([x['validation'] for x in logs]))
    return candidates[j],dict(grid=logs,index=j)
@T.no_grad()
def evaluate(w,D,a,seeds,limit=1000):
    # Environment execution resets the imagination state on each real observation.
    env=[gym.make(D.name) for s in seeds]
    try:
        X=np.stack([e.reset(seed=int(s))[0] for e,s in zip(env,seeds)])
        t0=X.copy();ret=np.zeros(len(X));done=np.zeros(len(X),bool);steps=np.zeros(len(X),int)
        cut=done.copy()
        zero=T.zeros(len(X),device=D.dev)
        for _ in range(limit):
            z=w.scale(w.encode((tensor(X,D.dev)-D.mu)/D.sd))
            action=a(z,0,zero,zero,zero+1).cpu().numpy()
            assert np.isfinite(action).all() and abs(action).max()<=1
            for j in np.flatnonzero(~(done|cut)):
                X[j],r,done[j],cut[j],_=env[j].step(action[j])
                ret[j]+=r;steps[j]+=1
            if (done|cut).all():break
        return dict(R=ret.tolist(),steps=steps.tolist(),termination=done.tolist(),truncation=cut.tolist(),t0=t0.tolist())
    finally:
        for e in env:e.close()
def returns(rows,D):
    W=draws(len(rows['post']['R']),2000)
    means={k:W@np.asarray(x['R'])/W.shape[1] for k,x in rows.items()}
    def pct(x,b):
        if np.min(b)<=1e-5 or x[0]<0:return None
        return ci(100*(x-b)/abs(b))
    return {k:dict(R=ci(x),D=D,D_pct=pct(x,np.full_like(x,D)),P_pct=pct(x,means['post']),
              pairs={j:dict(raw=ci(x-b),pct=pct(x,b)) for j,b in means.items() if j!=k})
            for k,x in means.items()}
