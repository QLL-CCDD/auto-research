import math,random,torch,numpy as np
from torch import nn
import torch.nn.functional as F
from lewm import ARPredictor, MLP, Embedder, SIGReg
from base import P
class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(192,eps=1e-6)
        self.qkv=nn.Linear(192,576)
        self.out=nn.Linear(192,192)
        self.ff=nn.Sequential(nn.LayerNorm(192,eps=1e-6),nn.Linear(192,768),nn.GELU(),nn.Linear(768,192))
    def forward(self,x):
        q,k,v=self.qkv(self.norm(x)).reshape(len(x),65,3,3,64).permute(2,0,3,1,4).unbind(0)
        x=x+self.out(F.scaled_dot_product_attention(q,k,v).transpose(1,2).flatten(2))
        return x+self.ff(x)
class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch=nn.Conv2d(3,192,8,8)
        self.cls=nn.Parameter(torch.randn(1,1,192)*.02)
        self.pos=nn.Parameter(torch.randn(1,65,192)*.02)
        self.blocks=nn.Sequential(*(TinyBlock() for _ in range(12)))
        self.norm=nn.LayerNorm(192,eps=1e-6)
        self.register_buffer('mean',torch.tensor([.485,.456,.406]))
        self.register_buffer('std',torch.tensor([.229,.224,.225]))
    def forward(self,x):
        x=(x.float()/255-self.mean)/self.std
        x=self.patch(x.permute(0,3,1,2)).flatten(2).transpose(1,2)
        return self.norm(self.blocks(torch.cat([self.cls.expand(len(x),-1,-1),x],1)+self.pos)[:,0])

class World(nn.Module):
    def __init__(self,arm,stats):
        super().__init__()
        self.arm=arm
        self.encoder=Vision()
        self.predictor=ARPredictor(num_frames=3,depth=6,heads=12,dim_head=64,mlp_dim=1792,input_dim=192,hidden_dim=192,dropout=.1)
        self.project=MLP(192,2048,192,nn.BatchNorm1d)
        self.post=MLP(192,2048,192,nn.BatchNorm1d)
        self.reg=SIGReg()
        self.idm=arm.startswith('IDM')
        self.action=Embedder(P['latent'] if self.idm else 5,emb_dim=192)
        self.register_buffer('mu',stats[0])
        self.register_buffer('std',stats[1])
        if self.idm:
            self.q=nn.Sequential(nn.Linear(4*192,512),nn.GELU(),nn.Linear(512,P['latent']))
    def encode(self,x):
        return self.project(self.encoder(x.flatten(0,1))).reshape(len(x),x.shape[1],192)
    def predict(self,z,a):
        return self.post(self.predictor(z,self.action((a-self.mu)/self.std)).flatten(0,1)).reshape_as(z)
    def infer(self,z):
        x=z[:,:3]
        prev=torch.cat((x[:,:1],x[:,:-1]),1)
        old=torch.cat((x[:,:1],prev[:,:-1]),1)
        history=torch.cat((old,prev,x) if self.arm=='IDM3' else (x,x,x),-1)
        return self.q(torch.cat((history,z[:,1:]),-1)),self.q(torch.cat((history,x),-1))
    def roll(self,z,hist,u):
        for action in u.split(1,dim=1):
            hist=torch.cat((hist,action),1)[:,-3:]
            y=self.predict(z[:,-3:],hist)[:,-1:]
            z=torch.cat((z,y),1)
        return y[:,0]

def setup(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

def bundle(arm,stats,device,initial=None):
    setup(P['seed'])
    m=World(arm,stats).to(device)
    if initial is not None:
        assert arm.startswith('Direct')
        for k in ('encoder','project'):getattr(m,k).load_state_dict(initial[k])
    opt=torch.optim.AdamW(m.parameters(),lr=P['lr'],weight_decay=P['wd'],fused=device=='cuda')
    def rate(i):
        w=P['warmup']
        return (i+1)/w if i<w else .5*(1+math.cos(math.pi*(i-w)/(P['steps']-w)))
    return m,opt,torch.optim.lr_scheduler.LambdaLR(opt,rate)

def update(b,x,a):
    m,opt,sched=b
    opt.zero_grad(set_to_none=True)
    z=m.encode(x)
    penalty=z.new_zeros(())
    if m.idm:
        assert a is None
        a,anchor=m.infer(z)
        penalty=P['anchor']*anchor.square().mean()+P['norm']*a.square().mean()
    y=m.predict(z[:,:3],a)
    mse=F.mse_loss(y,z[:,1:])
    reg=m.reg(z.transpose(0,1))
    loss=mse+P['sigreg']*reg+penalty
    loss.backward()
    norm=nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True)
    opt.step();sched.step()
    return torch.stack((loss,mse,reg,penalty,norm)).detach()

def solve(m,z,hist,goal,solver,seed):
    gen=torch.Generator(device=z.device).manual_seed(seed)
    def cost(u):
        y=m.roll(z.expand(len(u),-1,-1),hist.expand(len(u),-1,-1),u)
        return (y-goal).square().sum(-1)
    mean=z.new_zeros((1,P['horizon'],5))
    if solver=='Adam':
        u=mean.requires_grad_()
        opt=torch.optim.Adam([u],lr=P['adam'][1])
        for _ in range(P['adam'][0]):
            opt.zero_grad()
            cost(u).sum().backward()
            opt.step()
            with torch.no_grad():u.clamp_(-1,1)
        return u.detach()
    assert solver=='CEM'
    n,p,k=P['cem']
    std=torch.ones_like(mean)
    with torch.no_grad():
        for _ in range(n):
            u=(mean+std*torch.randn((p,*mean.shape[1:]),generator=gen,device=z.device)).clamp(-1,1)
            elite=u[cost(u).topk(k,largest=False).indices]
            mean=elite.mean(0,keepdim=True);std=elite.std(0,keepdim=True)
    return mean

