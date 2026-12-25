from base import *
from world import torch,solve
def unpack():
    assert sha('evaluation.zip')==read('packed.json')['sha']
    d=dict(np.load('evaluation.zip',allow_pickle=False))
    rows=read('data.json')['rows']
    v={k:{} for k in ('qpos','qvel','observations')}
    for n,r in enumerate(rows):
        i=r['index']
        for field,key in zip(v,['positions','velocity','frames']):
            v[field][i]=d[key][n]
            v[field][i+r['offset']]=d[key][n+32]
        assert digest(v['qpos'][i])==r['state'] and digest(d['frames'][n+32])==r['goal_pixels']
    return d,rows,v
def evaluate(m,hashes,device):
    d,rows,v=unpack()
    e=env_new()
    trials=[]
    try:
        for n,r in enumerate(rows):
            for planner in P['planners']:
                f=reset(e,r,v)
                assert digest(f)==hashes[n]['t0']
                images=[f];actions=[];times=[];dist=[]
                reason='horizon'
                for j in range(0,P['max_steps'],P['execute']):
                    t=time.perf_counter()
                    z=m.encode(torch.as_tensor(np.stack(images[-3:]+[d['frames'][n+32]])[None],device=device))
                    a=torch.as_tensor(np.asarray(actions[-2:],dtype='f').reshape(1,-1,5),device=device)
                    plan=solve(m,z[:,:-1],a,z[:,-1],planner,100*r['seed']+j)[0].cpu().numpy()
                    times.append(time.perf_counter()-t)
                    assert np.max(np.abs(plan))<=1
                    for u in plan[:P['execute']]:
                        f,_,done,trunc,_=e.step(u.copy())
                        actions.append(u.copy());images.append(f.copy())
                        err=float(np.linalg.norm(e._data.joint('object_joint_0').qpos[:3]-d['positions'][n+32,-7:-4]))
                        dist.append(err)
                        assert (err<=.04)==bool(e._compute_successes()[0])
                        if err<=.04 or done or trunc:
                            reason='success' if err<=.04 else 'terminated' if done else 'truncated'
                            break
                    if reason!='horizon':break
                trials.append(dict(**r,arm=m.arm,planner=planner,t0=hashes[n]['t0'],success=int(reason=='success'),reason=reason,steps=len(dist),
                    distances=dist,actions=np.asarray(actions).tolist(),plan_s=times))
                save(m.arm+'_trials.json',trials)
    finally:e.close()
    return trials

@torch.no_grad()
def diagnostics(m,device):
    d,_,_=unpack()
    assert d['ep'].tolist()==read('data.json')['fit']+read('data.json')['test']
    xs=[];us=[]
    for px in d['pixels']:
        z=m.encode(torch.tensor(px[None],device=device))[0]
        windows=z.unfold(0,4,1).transpose(-1,-2)
        u=m.infer(windows)[0][:,-1]
        xs.append(windows[:,2]);us.append(u)
    x,u=torch.stack(xs),torch.stack(us)
    targets=[torch.tensor(d[k],device=device) for k in ('a','da','dp')]
    out=dict()
    for key,X,Y in [('s_u',x,u),*zip(['u_a','u_da','u_dp'],[u]*3,targets)]:
        def split(a):return a[:34].flatten(0,1),a[34:].flatten(0,1)
        tr,te=split(X);y,yt=split(Y)
        mu=tr.mean(0); ym=y.mean(0)
        # OLS with rank-aware SVD on the fit split.
        coeff=torch.linalg.pinv(tr-mu,rtol=1e-5)@(y-ym)
        pred=((te-mu)@coeff+ym).reshape_as(Y[34:])
        assert pred.isfinite().all()
        out[key]=pred.cpu().numpy()
    out['truth_u']=u[34:].cpu().numpy()
    import io,base64
    f=io.BytesIO();np.savez_compressed(f,**out)
    return base64.b64encode(f.getvalue()).decode('ascii')

