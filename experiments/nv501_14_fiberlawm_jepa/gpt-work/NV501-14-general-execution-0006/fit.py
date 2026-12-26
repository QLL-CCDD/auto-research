from base import *
import training_checkpoint as ck
from world import bundle,update,torch,setup
from evaluate import diagnostics,evaluate
import traceback
VRAM=16000*1024**2
def compatible(devices,total,free):
    return devices==1 and total>=VRAM and free>=VRAM
def batch_pixels(x,frame):
    return x.index_select(0,frame.cpu().flatten()).view(*frame.shape,64,64,3).to(frame.device)
def spec(cfg):
    a=cfg['arm']
    return (root/('checkpoint_'+a),ck.RunIdentity(P['topic'],P['request_key'],P['attempt_id'],sha('protocol.json'),
           hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()),
           ck.CheckpointSchedule(P['steps'],P['every'],cfg['deadline'],True))
def child(cfg):
    t=time.time()
    arm=cfg['arm']
    setup(P['seed'])
    assert torch.cuda.device_count()==1 and cfg['device']==str(getattr(torch.cuda.get_device_properties(0),'uuid','unknown'))
    torch.cuda.set_per_process_memory_fraction(VRAM/torch.cuda.get_device_properties(0).total_memory)
    assert all(sha(k)==v for k,v in cfg['code'].items())
    D=read('data.json')
    f=Path(cfg['path'])
    assert sha(f)==D['files']['trainfile']['sha256']
    group='video' if arm.startswith('IDM') else '100' if arm=='Oracle' else arm[-1]
    eps=torch.tensor(D['splits'][group],device='cuda')
    num=len(eps)*998
    initial=None
    if arm.startswith('Direct'):
        assert sha('video.pt')==cfg['video']
        initial=torch.load('video.pt',map_location='cpu',weights_only=True)
    with np.load(f) as z:
        term=z['terminals']
        assert np.array_equal(np.flatnonzero(term),np.arange(1000,1001000,1001))
        if group=='video':
            a=None
            stats=(torch.zeros(16),torch.ones(16))
        else:
            a=torch.from_numpy(z['actions']).to('cuda')
            selected=a.view(1000,1001,5)[eps,:1000]
            assert selected.abs().max()<=1
            std,mu=torch.std_mean(selected.flatten(0,1),dim=0)
            stats=mu,std.clamp_min(1e-6)
        px=z['observations']
        assert px.shape==(1001000,64,64,3) and px.dtype==np.uint8
        x=torch.from_numpy(px)
        del px
    meta=dict(arm=arm,seed=P['seed'],group=group,windows=num,load_s=time.time()-t,stats=[s.tolist() for s in stats])
    offsets=torch.arange(4,device='cuda')
    def build():
        b=bundle(arm,stats,'cuda',initial)
        m,opt,sch=b
        meta['params']=sum(p.numel() for p in m.parameters())
        assert all(p.dtype==torch.float32 for p in m.parameters())
        last=[-1,None]
        def batch(i):
            # Deterministic permutations indexed by global step. Continue across epoch boundaries.
            start=(i-1)*P['batch']
            parts=[]
            while sum(map(len,parts))<P['batch']:
                epoch,j=divmod(start,num)
                if last[0]!=epoch:
                    gen=torch.Generator(device='cuda').manual_seed(1000*P['seed']+epoch)
                    last[:]=epoch,torch.randperm(num,device='cuda',generator=gen)
                take=min(P['batch']-sum(map(len,parts)),num-j)
                parts.append(last[1][j:j+take]);start+=take
            ix=torch.cat(parts)
            return (eps[ix//998]*1001+ix%998)[:,None]+offsets
        def step(i):
            frame=batch(i)
            images=batch_pixels(x,frame)
            actions=None if a is None else a[frame[:,:3]]
            if i==1:
                ix=frame.cpu()
                assert torch.equal(images.cpu(),x[ix])
                if a is not None: assert torch.equal(actions.cpu(),a.cpu()[ix[:,:3]])
                meta['batch_check']=dict(indices=digest(ix.numpy()),pixels=digest(images.cpu().numpy()),
                    actions=None if actions is None else digest(actions.cpu().numpy()))
            val=update(b,images,actions)
            if i==1 or i%100==0:
                rec=dict(step=i,loss=val.tolist(),lr=sch.get_last_lr()[0],wall=time.time()-t,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
                assert rec['reserved']<=VRAM
                assert np.isfinite(rec['loss']).all()
                save(arm+'_s%05d.json'%i,rec)
                if i%400==0:print(arm,rec,flush=True)
        def finish():
            m.eval().requires_grad_(False)
            p=arm+'.pt'
            torch.save(m.state_dict(),p+'.tmp');os.replace(p+'.tmp',p)
            meta.update(weights=str(root/p),sha256=sha(p),train_end_s=time.time()-t)
            if arm=='IDM3':
                torch.save({k:getattr(m,k).state_dict() for k in ('encoder','project')},'video.tmp')
                os.replace('video.tmp','video.pt')
                meta['video']=sha('video.pt')
            if m.idm:
                save(arm+'_pred.json',dict(npz=diagnostics(m,'cuda')))
            else:
                trials=evaluate(m,cfg['hashes'],'cuda')
                assert len(trials)==64
                meta['counts']={k:sum(row['success'] for row in trials if row['planner']==k) for k in P['planners']}
            meta.update(total_s=time.time()-t,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
            return meta
        return ck.Training(m,opt,step,finish,None,None,None,scheduler=sch)
    out=ck.run_training(*spec(cfg),build,resume_only=os.getenv('AUTORESEARCH_TRAINING_RESUME_ONLY')=='1')
    save(arm+'_done.json',dict(result=out.result,step=out.step,cached=out.cached,replays=out.replay_count))
if __name__=='__main__':
    try:child(read('run.json'))
    except Exception:
        save('err.json',dict(trace=traceback.format_exc()))
        raise

