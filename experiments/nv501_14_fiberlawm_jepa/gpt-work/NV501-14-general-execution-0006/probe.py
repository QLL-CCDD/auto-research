import os,time,sys,subprocess,traceback,signal,shutil,importlib,importlib.util,importlib.metadata as md
start=time.time()
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl')
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ['PYTHONPATH']=os.pathsep.join([str(Path('deps').resolve()),os.environ.get('PYTHONPATH',''),'/root/gpufree-data/pydeps'])
sys.path.insert(0,str(Path('deps').resolve()))
sys.path.append('/root/gpufree-data/pydeps')
from base import *
cancel=False
def stop(sig,frame):
    global cancel
    cancel=True
    raise SystemExit(128+sig)
def cpu():
    t=os.times()
    return t.user+t.system+t.children_user+t.children_system
def cache():
    import urllib.request
    info=read('data.json')['files']['trainfile']
    for p in (Path(P['cache']),Path.home()/'.ogbench/data',root):
        f=p/P['trainfile']
        if f.is_file() and sha(f)==info['sha256']:return f
    target=root/P['trainfile']
    tmp=target.with_suffix('.partial')
    for _ in range(2):
        try:
            n=tmp.stat().st_size if tmp.exists() else 0
            req=urllib.request.Request(info['url'],headers={'Range':f'bytes={n}-'})
            with urllib.request.urlopen(req,timeout=20) as res:
                if res.status==206:assert res.headers['Content-Range'].startswith(f'bytes {n}-')
                else:assert res.status==200;n=0
                with open(tmp,'ab' if n else 'wb') as f:
                    for block in iter(lambda:res.read(1048576),b''):
                        if time.time()-start>460:raise TimeoutError('cache fill')
                        f.write(block)
            assert sha(tmp)==info['sha256']
            os.replace(tmp,target)
            return target
        except Exception:
            if _ or time.time()-start>460:raise

def main(r):
    from checks import regression,unpack,setup,torch
    from fit import spec,ck,compatible,VRAM
    files=read('manifest.json')
    assert all(sha(k)==v for k,v in files.items())
    files['manifest.json']=sha('manifest.json')
    r.update(files=files,remote=str(root),parity=parity(),stage='device')
    setup(P['seed'])
    prop=torch.cuda.get_device_properties(0)
    r['device']=dict(name=prop.name,uuid=str(getattr(prop,'uuid','unknown')),torch=str(torch.__version__),
        cuda=torch.version.cuda,python=sys.version,numpy=np.__version__,tf32=[torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32])
    free,total=torch.cuda.mem_get_info()
    r['device'].update(free=free,total=total,requested=VRAM,visible=torch.cuda.device_count())
    assert compatible(torch.cuda.device_count(),min(prop.total_memory,total),free),r['device']
    torch.cuda.set_per_process_memory_fraction(VRAM/prop.total_memory)
    assert shutil.disk_usage(root).free>6_000_000_000
    r['stage']='dependencies'
    packages={'ogbench':'1.2.2','gymnasium':'1.2.2','mujoco':'3.3.7','dm-control':'1.0.34'}
    def version(k):
        try:return md.version(k)
        except md.PackageNotFoundError:return None
    if any(version(k)!=v for k,v in packages.items()):
        subprocess.run([sys.executable,'-m','pip','install','--retries','1','--timeout','15','--target','deps',
            'numpy=='+np.__version__,*[k+'=='+v for k,v in packages.items()]],check=True,timeout=155)
        importlib.invalidate_caches()
    r['versions']={k:version(k) for k in packages}
    assert r['versions']==packages
    r['stage']='data'
    f=cache()
    r.update(train=str(f),cache_ready_s=time.time()-start)
    r['stage']='regression'
    r['check']=regression('cuda')
    torch.cuda.empty_cache()
    r['device']['regression_peak']=torch.cuda.max_memory_allocated()
    d,rows,v=unpack()
    e=env_new()
    try:r['reset']=check_reset(e,v,rows)
    finally:e.close()
    timing=r['check']['Oracle']
    # Original calibration, plus any observed slower planner. Allow 1.6x each solve.
    train_s=P['steps']*.195
    plan_s=32*10*sum(max(timing[k]['s'],base)*1.6 for k,base in [('CEM',.145),('Adam',.495)])
    estimates={a:train_s+95+(plan_s+65 if a in P['arms'] else 55) for a in P['order']}
    deadline=start+P['wall']-P['deadline_margin']
    r['budget']=dict(estimates=estimates.copy(),updated=estimates,deadline=deadline,elapsed=time.time()-start,cpu=cpu(),plan_s=plan_s)
    if sum(estimates.values())>min(deadline-time.time(),P['cpu']-cpu()-100):
        r.update(status='not_run',stage='budget_gate')
        return
    for arm in P['order']:
        r['stage']=arm
        if time.time()+estimates[arm]>deadline or cpu()+estimates[arm]>P['cpu']-100:
            r.update(stage='budget_before_'+arm,status='infrastructure')
            return
        cfg=dict(arm=arm,path=str(f),code=files,deadline=deadline,hashes=r['reset'],device=r['device']['uuid'],versions=r['versions'],
                 video=r['runs']['IDM3']['result']['video'] if arm.startswith('Direct') else None)
        save('run.json',cfg)
        before=cpu();then=time.time()
        def remaining():
            done=sorted(root.glob(arm+'_s*.json'))
            if not done:return False
            need=estimates[arm]-max(0,read(done[-1])['step']-P['every'])*.195
            return time.time()+need<deadline and cpu()+need<P['cpu']-100
        status=ck.supervise_training([sys.executable,'-B',str(root/'fit.py')],*spec(cfg),remaining_budget=remaining,cancelled=lambda:cancel)
        r['costs'][arm]=dict(cpu=cpu()-before,wall=time.time()-then,rc=status)
        if status:raise RuntimeError((arm,status))
        result=read(arm+'_done.json')
        result['checkpoint']={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in
            spec(cfg)[0].rglob('*') if p.is_file() and p.stat().st_size>1048576}
        r['costs'][arm]['checkpoint_digest_s']=time.time()-then-r['costs'][arm]['wall']
        r['runs'][arm]=result
        assert result['step']==P['steps']
        print('arm',arm,result,flush=True)
        curve=[read(arm+'_s%05d.json'%i) for i in (100,P['steps'])]
        step_s=(curve[1]['wall']-curve[0]['wall'])/(P['steps']-100)
        r['costs'][arm]['step_s_including_saves']=step_s
        for later in P['order'][P['order'].index(arm)+1:]:
            if (arm in P['arms'])==(later in P['arms']):
                estimates[later]=max(estimates[later],step_s*P['steps']+95+(plan_s+65 if later in P['arms'] else 55))
        if arm=='Oracle':
            oracle=result['result']['counts']
            if max(oracle.values())<16:
                r.update(stage='Oracle_below_half_both',status='completed')
                return
        if arm=='Direct1':
            counts=result['result']['counts']
            if all(oracle[k]-counts[k]<3.2 for k in oracle):
                r.update(stage='Direct1_within_10pp_both',status='completed')
                return
    r.update(stage='matrix_complete',status='completed')
if __name__=='__main__':
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGXCPU):signal.signal(sig,stop)
    r=dict(request=P['request_key'],attempt=P['attempt_id'],stage='start',status='infrastructure',runs={},costs={},trials={},pred={},curve={})
    try:main(r)
    except Exception:r['trace']=traceback.format_exc()
    if Path('err.json').exists():r['error']=read('err.json')
    for arm in P['order']:
        r['curve'][arm]=[read(f) for f in sorted(root.glob(arm+'_s*.json'))]
        for key,field in [('trials','trials'),('pred','pred')]:
            p=Path(arm+'_'+field+'.json')
            if p.exists():r[key][arm]=read(p)
    r.update(cpu_s=cpu(),wall_s=time.time()-start)
    save(sys.argv[1],r)

