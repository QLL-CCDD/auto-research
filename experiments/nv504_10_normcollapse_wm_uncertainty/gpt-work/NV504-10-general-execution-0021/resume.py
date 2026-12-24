"""One authenticated checkpoint per optimizer. No live simulator during training."""
import os, time, hashlib, json, random, tempfile
from pathlib import Path
import torch as T, numpy as np
import training_checkpoint as cp
from assets import ROOT, TASKS, write, sha
REQUEST='NV504-10-general-execution-0021-ff4d841b58'
ATTEMPT='a1_87de6a22'
PACKET='8a4f18b44506158f3401c6b84f9f4e754109c76e3f353f059493d3dc1761fa8d'
def hash_json(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def code():
    return hash_json([PACKET,{p.name:sha(p) for p in ROOT.glob('*.py')},os.getenv('NV_RUNTIME')])
protocol=code()
def binding(label,initial,steps,interval):
    identity=cp.RunIdentity('NV504-10',REQUEST,ATTEMPT,protocol,hash_json([TASKS,label,initial,os.getenv('NV_RUNTIME')]))
    schedule=cp.CheckpointSchedule(steps,interval,float(os.environ['NV_DEADLINE'])-110,True)
    return identity,schedule
def anchor():
    return binding('stream-test','fixed-seed-717',6,2)
class Trace:
    def __init__(self):self.values=[]
    def state_dict(self):return dict(values=self.values)
    def load_state_dict(self,state):self.values=state['values']
def regression(dev):
    def build(interrupt):
        random.seed(717); np.random.seed(717); T.manual_seed(717)
        m=T.nn.Linear(4,2).to(dev)
        opt=T.optim.Adam(m.parameters())
        sched=T.optim.lr_scheduler.StepLR(opt,2)
        trace=Trace()
        def step(n):
            x=T.randn(8,4,device=dev)
            opt.zero_grad()
            loss=m(x).square().sum()
            loss.backward();opt.step();sched.step()
            trace.values.append([loss.item(),np.random.rand(),random.random(),T.rand(1).item()])
            if interrupt and n==3:raise InterruptedError
        def result():
            return dict(trace=trace.values,model=[p.tolist() for p in m.parameters()],lr=opt.param_groups[0]['lr'])
        return cp.Training(m,opt,step,result,trace,None,None,scheduler=sched)
    ref=build(False)
    for n in range(1,7):ref.step(n)
    home=Path(os.environ['NV_HOME'])
    path=home/'control'
    if not (home/'interrupted').exists():
        try:cp.run_training(path,*anchor(),lambda:build(True),resume_only=os.getenv('AUTORESEARCH_TRAINING_RESUME_ONLY')=='1')
        except InterruptedError:(home/'interrupted').touch()
    outcome=cp.run_training(path,*anchor(),lambda:build(False),resume_only=True)
    cached=cp.run_training(path,*anchor(),lambda:None,resume_only=True)
    assert outcome.result==cached.result==ref.finish() and cached.cached and outcome.replay_count>=1
    return dict(device=dev,matched=True,cached=True,replays=outcome.replay_count,sha=hash_json(outcome.result))
group=''
records=[]
def fit(name,mods,opt,steps,loss,clip=False):
    model=T.nn.ModuleList(mods)
    trace=Trace()
    def step(n):
        v=loss()
        opt.zero_grad();v.backward()
        if clip:T.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if n-1 in (0,1,steps//2,steps-1):trace.values.append(v.item())
    if 'NV_HOME' not in os.environ:
        for n in range(1,steps+1):step(n)
        return trace.values
    home=Path(os.environ['NV_HOME'])
    key=group+'/'+name
    initial=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    ident,sched=binding(key,initial,steps,min(500,steps))
    path=home/hash_json(key)[:20]
    def build():return cp.Training(model,opt,step,lambda:trace.values,trace,None,None)
    seen=path.with_suffix('.started')
    resume=seen.exists() or path.exists()
    if not resume:seen.touch(exist_ok=False)
    t=time.monotonic();cpu=time.process_time()
    save_seconds=[0.,0.]
    capture=cp._Store.capture
    def measure(*args,**kw):
        t0=time.monotonic();c0=time.process_time()
        try:return capture(*args,**kw)
        finally:
            save_seconds[0]+=time.monotonic()-t0
            save_seconds[1]+=time.process_time()-c0
    cp._Store.capture=measure
    try:result=cp.run_training(path,ident,sched,build,resume_only=resume)
    finally:cp._Store.capture=capture
    if result.cached:
        store=cp._Store(path,ident,sched)
        with store.open(True):cp._restore_training_state(build(),store.load(steps))
    records.append(dict(key=key,inputs=ident.inputs_sha256,steps=result.step,cached=result.cached,
        save_wall=save_seconds[0],save_cpu=save_seconds[1],replays=result.replay_count,wall=time.monotonic()-t,cpu=time.process_time()-cpu))
    return result.result
def selftest(dev):
    T.set_num_threads(1)
    os.environ['NV_DEADLINE']=str(time.time()+300)
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        os.environ['NV_HOME']=d
        result=regression(dev)
        def sample():
            T.manual_seed(33);m=T.nn.Linear(4,2).to(dev)
            y=fit('example',[m],T.optim.Adam(m.parameters()),4,lambda:m(T.randn(3,4,device=dev)).square().mean())
            return y,m.weight.tolist(),T.rand(1,device=dev).item()
        assert sample()==sample() and records[-1]['cached']
        result.update(records=records,cpu_seconds=time.process_time())
        write(ROOT/'checkpoint_test.json',result)
        print(result)
if __name__=='__main__':selftest('cpu')