import numpy as np
import torch as T, torch.nn as nn, torch.nn.functional as F
import gymnasium as gym, h5py, hashlib
import tier1_harness as th
import resume as ck
from assets import ROOT,TASKS,json
from preflight import ARMS
K=5
def net(n,m,w=128):
    return nn.Sequential(nn.Linear(n,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,m))
def frozen(mod):
    return mod.eval().requires_grad_(False)
def digest(mod):
    return hashlib.sha256(b''.join(x.detach().cpu().numpy().tobytes() for x in mod.state_dict().values())).hexdigest()
def tensor(x,dev):return T.as_tensor(x,dtype=T.float32,device=dev)
def cat(*x):return T.cat(x,-1)
def var(x):return x.var(0,unbiased=False).mean(-1)
def setup(dev):
    T.set_num_threads(1)
    T.set_default_dtype(T.float32)
    T.set_float32_matmul_precision('highest')
    T.backends.cuda.matmul.allow_tf32=False
    T.backends.cudnn.allow_tf32=False
    assert not T.is_autocast_enabled() and not T.backends.cuda.matmul.allow_tf32
    if dev=='cuda':assert T.cuda.device_count()==1
class Data:
    def __init__(self,t,dev,smoke=False,base=ROOT):
        self.t,self.dev,self.quick=t,dev,smoke
        self.name=TASKS[t][0]
        rows=json.loads((ROOT/(t+'_episode_map.json')).read_bytes())['rows']
        X=[]; self.val=[]; totals=[]
        with h5py.File(base/(t+'_main_data.hdf5'),'r') as f:
            for i,s,n,split,*_ in rows:
                if smoke and ((split=='train' and len(X)>=4) or (split!='train' and len(self.val)>=18)):continue
                g=f[f'episode_{i}']
                x,a,r,d,tr=[g[k][:] for k in ('observations','actions','rewards','terminations','truncations')]
                assert len(x)==n+1 and len(a)==n and abs(a).max()<=1
                totals.append(float(r.sum(dtype=np.float64)))
                if split=='train':
                    ret=np.cumsum(r[::-1],dtype=np.float64)[::-1]/np.arange(n,0,-1)
                    # Finite-horizon discounted returns, computed only inside this episode.
                    z=0.
                    for j in range(n-1,-1,-1):
                        z=float(r[j])+.99*z
                        ret[j]=z*.01
                    X.append(np.column_stack([x[:-1],a,x[1:],r,d,ret]).astype('f'))
                else:self.val.append((i,s,n,x[:16],a[:15],r[:15],d[:15],tr[:15]))
        self.D=float(np.mean(totals))
        self.n,self.m=x.shape[1],a.shape[1]
        self.x,self.a,self.y,self.r,self.d,self.v=tensor(np.concatenate(X),dev).split([self.n,self.m,self.n,1,1,1],1)
        self.mu=self.x.mean(0);self.sd=self.x.std(0).clamp_min(1e-4)
        self.x=(self.x-self.mu)/self.sd;self.y=(self.y-self.mu)/self.sd
        self.rmu=self.r.mean();self.rsd=self.r.std().clamp_min(.01)
        self.fold=np.random.default_rng(42).permutation(len(self.val))%3
    def idx(self,*shape):return T.randint(len(self.x),shape,device=self.dev)
    def behavior(self,seed):
        T.manual_seed(seed)
        self.pi=net(self.n,self.m).to(self.dev)
        opt=T.optim.Adam(self.pi.parameters(),lr=.002)
        def behavior_loss():
            i=self.idx(512)
            loss=F.mse_loss(self.pi(self.x[i]).tanh(),self.a[i])
            return loss
        ck.fit('behavior',[self.pi],opt,2 if self.quick else 3000,behavior_loss)
        frozen(self.pi)
        self.noise=(self.pi(self.x[:65536]).tanh()-self.a[:65536]).std(0).clamp_min(.02)
    @T.no_grad()
    def replay(self,identity=False):
        # A single reset anchor for every original calibration trajectory, no survivor preselection.
        N=len(self.val); A=1 if identity else 4
        env=gym.make(self.name)
        obs=np.zeros((N,A,16,self.n));act=np.zeros((N,A,15,self.m),'f')
        log=np.zeros((N,A,15,7),'f')
        alive=np.ones((N,A),bool);mx=0.
        rng=np.random.default_rng(4701)
        direction=rng.choice([-1.,1.],(N,self.m))
        random=rng.uniform(-1,1,(N,15,self.m))
        mu,sd=[v.cpu().numpy() for v in (self.mu,self.sd)]
        if not identity:
            import copy
            policy=copy.deepcopy(self.pi).cpu()
            noise=self.noise.cpu().numpy()
        try:
            for i,(eid,s,n,x,a,r,d,tr) in enumerate(self.val):
                for k in range(A):
                    ob,_=env.reset(seed=s)
                    obs[i,k,0]=ob
                    assert abs(ob-x[0]).max()<=1e-6
                    for h in range(15):
                        if k==0 and h>=n:break
                        pred=policy(tensor((ob-mu)/sd,'cpu')).tanh().numpy() if not identity else a[h]
                        u=a[h] if not k else random[i,h] if k==3 else pred+direction[i]*[0,.1,.45][k]
                        b=np.clip(u,-1,1).astype('f')
                        act[i,k,h]=b
                        ob,rew,done,cut,_=env.step(b)
                        obs[i,k,h+1]=ob
                        if k==0:
                            mx=max(mx,float(abs(x[h+1]-ob).max()),abs(float(r[h])-rew))
                            assert done==d[h] and cut==tr[h] and mx<=1e-6,(eid,h,mx)
                        log[i,k,h]=[1,done,cut,np.linalg.norm(b-pred),np.mean(abs(u)>1),
                                    0 if identity else np.linalg.norm((b-pred)/noise),rew]
                        if done or cut:break
        finally:env.close()
        th.assert_zero_t0_leakage({'file':np.stack([row[3][0] for row in self.val]),
                                   **{str(k):obs[:,k,0] for k in range(A)}},atol=1e-6)
        if identity:return dict(n=N,max_abs=mx,steps=int(log[...,0].sum()))
        self.obs=tensor((obs-mu)/sd,self.dev);self.act=tensor(act,self.dev)
        self.log=log;self.valid=tensor(log[...,0],self.dev).bool()
        return dict(id=np.array([v[:3] for v in self.val]),start=np.zeros(N,int),fold=self.fold,
                    actions=act,obs=obs.astype('f'),log=log,mu=mu,sd=sd,direction=direction)
class Layer(nn.Module):
    def __init__(self,n,m):
        super().__init__()
        self.w=nn.Parameter(T.randn(K,n,m)/n**.5)
        self.b=nn.Parameter(T.zeros(K,1,m))
    def forward(self,x):return T.bmm(x,self.w)+self.b
class WM(nn.Module):
    def __init__(self,D,kind):
        super().__init__()
        self.kind=kind
        self.l=l=D.n if kind=='state' else 64
        self.enc=nn.Identity() if kind=='state' else net(D.n,l)
        self.norm=nn.LayerNorm(l,eps=1e-5) if kind=='ln' else nn.Identity()
        self.dyn=nn.Sequential(Layer(l+D.m,128),nn.SiLU(),Layer(128,128),nn.SiLU(),Layer(128,l+2))
        self.inv=net(2*l,D.m+1)
        self.value=net(l,1)
        self.read=net(l,D.n) if kind!='state' else nn.Identity()
        self.to(D.dev)
    def proj(self,x):
        return (x.unflatten(-1,(-1,8)).softmax(-1).flatten(-2) if self.kind=='sim' else self.norm(x))
    def encode(self,x):return self.proj(self.enc(x))
    def scale(self,z):return (z-.125)*8 if self.kind=='sim' else z
    def step(self,z,a):
        x=cat(self.scale(z),a)
        if x.ndim==2:x=x.expand(K,-1,-1)
        y=self.dyn(x)
        u=y[...,:self.l]
        if self.kind=='state':u=u+z
        return u,self.proj(u),y[...,self.l],y[...,self.l+1]
    def fit(self,D):
        def train(mods,steps,loss):
            opt=T.optim.Adam([p for m in mods for p in m.parameters()],lr=.0015)
            trace=ck.fit(next(names),mods,opt,2 if D.quick else steps,loss)
            assert np.isfinite(trace).all()
            return trace
        names=iter((['encoder'] if self.kind!='state' else [])+['dynamics','read_value'])
        out={}
        if self.kind!='state':
            def repr_loss():
                i=D.idx(512)
                z,y=[self.scale(self.encode(x[i])) for x in (D.x,D.y)]
                # Preserve local structure, predict inverse dynamics and reward, no reconstruction.
                target=cat(D.a[i],(D.r[i]-D.rmu)/D.rsd)
                return F.mse_loss(self.inv(cat(z,y)),target)+.1*F.relu(.35-z.std(0)).mean()+.02*(z-y).square().mean()
            out['encoder']=train([self.enc,self.norm,self.inv],2000,repr_loss)
        frozen(self.enc);frozen(self.norm)
        with T.no_grad():
            x=T.cat([self.encode(b) for b in D.x.split(8192)])
            y=T.cat([self.encode(b) for b in D.y.split(8192)])
        def model_loss():
            i=D.idx(K,512)
            u,p,r,d=self.step(x[i],D.a[i])
            return F.mse_loss(self.scale(p),self.scale(y[i]))+.25*F.mse_loss(r,((D.r[i]-D.rmu)/D.rsd).squeeze(-1))+F.binary_cross_entropy_with_logits(d,D.d[i].squeeze(-1))
        out['dynamics']=train([self.dyn],5000,model_loss)
        frozen(self.dyn)
        def read_loss():
            i=D.idx(512);z=self.scale(x[i])
            loss=F.mse_loss(self.value(z),D.v[i])
            if self.kind!='state':loss=loss+F.mse_loss(self.read(z),D.x[i])
            return loss
        out['train_only_readout_value']=train([self.read,self.value],1800,read_loss)
        frozen(self)
        out.update(sha=digest(self),latent_std=x.std(0).mean().item(),member_sd=self.dyn[0].w.std(0).mean().item())
        assert out['latent_std']>1e-5 and out['member_sd']>0
        return out
