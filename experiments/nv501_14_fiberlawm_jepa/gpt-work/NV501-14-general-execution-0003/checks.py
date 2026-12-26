from base import *
from world import *
from evaluate import unpack
import training_checkpoint as ck
def replay(device,folder):
    class Interrupt(Exception):pass
    calls=[]
    def make():
        setup(P['seed'])
        m=nn.Linear(4,1).to(device)
        opt=torch.optim.AdamW(m.parameters())
        def step(i):
            opt.zero_grad()
            y=m(torch.randn(4,4,device=device)).sum()
            calls.append((i,y.item()))
            y.backward();opt.step()
            if i==2 and len(calls)==2:raise Interrupt()
        return ck.Training(m,opt,step,lambda:m.weight.tolist(),None,None,None)
    identity=ck.RunIdentity(P['topic'],P['request_key'],P['attempt_id'],sha('protocol.json'),sha('checks.py'))
    spec=(root/folder,identity,ck.CheckpointSchedule(2,1,time.time()+300,True),make)
    try:ck.run_training(*spec)
    except Interrupt:pass
    result=ck.run_training(*spec,resume_only=True)
    cached=ck.run_training(*spec,resume_only=True)
    assert len(calls)==3 and calls[1]==calls[2] and cached.cached and result.result==cached.result
    return dict(calls=calls,replay_count=result.replay_count,cached=cached.cached)
def regression(device):
    t=time.process_time()
    d,r,v=unpack()
    report=dict(replay=replay(device,'test_'+device),parity=parity())
    x=torch.tensor(d['pixels'][:4,:4],device=device)
    a=torch.tensor(d['a'][:4,:3],device=device)
    for arm in ('Oracle','IDM1','IDM3','Direct1'):
        width=16 if 'IDM' in arm else 5
        stats=(torch.zeros(width),torch.ones(width))
        b=bundle(arm,stats,device,init if arm=='Direct1' else None)
        m=b[0]
        loss=update(b,x,None if m.idm else a)
        assert loss.isfinite().all()
        m.eval().requires_grad_(False)
        z=m.encode(x)
        rec=dict(params=sum(p.numel() for p in m.parameters()),loss=loss.tolist())
        report[arm]=rec
        if m.idm:
            zz=z.clone();zz[:,0]+=1
            diff=float((m.infer(z)[0][:,-1]-m.infer(zz)[0][:,-1]).abs().max())
            rec['history_delta']=diff
            assert (diff>0)==(arm=='IDM3')
            init={k:getattr(m,k).state_dict() for k in ('encoder','project')}
        elif arm=='Oracle':
            for solver in P['planners']:
                t0=time.perf_counter()
                u=solve(m,z[:1,:1],a[:1,:0],z[:1,-1],solver,14101)
                assert 0<float(u.abs().max())<=1
                rec[solver]=dict(s=time.perf_counter()-t0,max_abs=float(u.abs().max()))
    report['cpu']=time.process_time()-t
    return report
if __name__=='__main__':
    out=regression('cpu')
    save('regression.json',out);print(out)

