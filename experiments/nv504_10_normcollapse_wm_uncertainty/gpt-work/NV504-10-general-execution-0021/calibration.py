from diagnose import *
class Prop(nn.Module):
    def __init__(self,l,m):
        super().__init__()
        self.f=nn.Sequential(nn.Linear(l+m+3,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,z,a,h,gf,ratio,prev):
        gamma=1+.2*self.f(cat(z,a,T.stack([T.full_like(gf,(h+1)/15),T.log1p(gf),ratio],-1))).squeeze(-1).sigmoid()
        return gamma*prev+gf
def seq(prop,w,D,m):
    v=T.zeros_like(m['gf'][...,0]);series=[]
    for h in range(15):
        v=prop(w.scale(m['z'][...,h,:]),D.act[...,h,:],h,m['gf'][...,h],m['sd'][...,h,:].mean(-1),v)
        series.append(v)
    return T.stack(series,-1)
def mapping(x,y,mask):
    # Same monotone, positive log-linear scale calibration per horizon.
    wt=mask.float()/mask.float().sum(0).clamp_min(1)
    lx=x.clamp_min(1e-12).log();ly=y.clamp_min(1e-9).log()
    dx=lx-(wt*lx).sum(0)
    slope=((wt*dx*ly).sum(0)/((wt*dx.square()).sum(0)+.001)).clamp(.01,3)
    offset=(wt*(ly-slope*lx)).sum(0)
    adjust=(wt*y*(-offset-slope*lx).clamp(-25,25).exp()).sum(0).clamp_min(1e-8).log()
    return slope,offset+adjust
def calibrated(x,pair):
    a,b=pair
    return (a*x.clamp_min(1e-12).log()+b).clamp(-20,15).exp()
def nll(err,pred):return .5*(np.log(2*np.pi)+pred.log()+err/pred)
def fit_cal(w,D,m,p,fold):
    tr=T.as_tensor(D.fold!=fold,device=D.dev)
    mask=D.valid[tr,0]
    y=m['err'][tr,0]
    scores={'post':m['post']}
    prop=None
    if w.kind!='state':
        prop=Prop(w.l,D.m).to(D.dev)
        opt=T.optim.Adam(prop.parameters(),lr=.005)
        def prop_loss():
            sx=seq(prop,w,D,m)[tr,0]
            ab=mapping(sx.detach(),y,mask)
            loss=nll(y,calibrated(sx,ab))[mask].mean()
            return loss
        ck.fit('calibration/'+str(fold),[prop],opt,2 if D.quick else 90,prop_loss)
        frozen(prop)
        scores.update(raw=m['raw'],gf=m['gf'],cum=T.stack([m['gf'][...,:j].sum(-1) for j in range(1,16)],-1),pets=p['post'],
                      pets_gf=p['gf'],mobile=m['mobile'],iso=seq(prop,w,D,m))
    params={k:mapping(x[tr,0],y,mask) for k,x in scores.items()}
    high=T.stack([T.quantile(y[:,h][mask[:,h]],.75) for h in range(15)])
    return prop,params,scores,high
def crossfit(w,D,m,p):
    oof={};cal={};target=T.zeros_like(m['err'],dtype=T.bool)
    for fold in range(3):
        prop,params,x,high=fit_cal(w,D,m,p,fold)
        test=T.as_tensor(D.fold==fold,device=D.dev)
        target[test]=m['err'][test]>high
        for name,v in x.items():
            oof.setdefault(name,T.zeros_like(v))[test]=v[test]
            cal.setdefault(name,T.zeros_like(v))[test]=calibrated(v[test],params[name])
    loss={k:nll(m['err'],v) for k,v in cal.items()}
    a,b,c=cpu(oof),cpu(cal),cpu(loss)
    result={}
    for k in [1,2,3]:
        for h in [9,14]:
            result[f'{k}/{h+1}']=long_metrics(a,m['err'].cpu().numpy(),D.log[...,0].astype(bool),k,h,
                                              target.cpu().numpy(),c)
    arrays={'high':target.cpu().numpy()}
    for label,d in [('score',a),('scale',b),('nll',c)]:
        arrays.update({label+'_'+k:v for k,v in d.items()})
    # Final refit on offline ID only, never on the real OOD or evaluation outcomes.
    prop,params,_,_=fit_cal(w,D,m,p,-1)
    return result,arrays,prop,params
