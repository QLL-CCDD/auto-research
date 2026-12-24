"""Single queue group. Runtime selection and bounded isolated repair precede training."""
import os,sys,subprocess,shutil,signal,time,traceback,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT if (ROOT/"tier1_harness.py").is_file() else next((p.parent for p in ROOT.parents if p.name=="experiments"),ROOT)
COMMON=REPO/"experiments"/"common"
PUBLIC="5be21011eeb9d95a87c04f7d9958f39a657d42300ae4e51ff93d2497c0be8ffb"
paths=list(dict.fromkeys(map(str,[ROOT,COMMON,REPO,ROOT/"scripts",REPO/"scripts",ROOT/"deps"])))
sys.path[:]=list(dict.fromkeys(paths+sys.path))
os.environ["PYTHONPATH"]=os.pathsep.join(dict.fromkeys(paths+[x for x in os.getenv("PYTHONPATH","").split(os.pathsep) if x and Path(x).is_absolute()]))
from assets import write,json,sha
EXPECTED={'run.py': 'dfadd7f892f08cebfc523ee4ca0a3ad0be4ff75d98544bf0f9badf97c72d144a', 'assets.py': 'f970c40c3b65604fb28ec76aa0074976c388905c256b6e3b974c940b92e0b5d6', 'preflight.py': '62d2528b509afef188f372b51ab95a1366fbf979c29fe0c2980bd1a54956fb2e', 'world.py': 'f2a99f614acd221f3446391df8dd32046e2caa01c8d0460a2acdca417a5799ce', 'diagnose.py': 'facbafa713654385cc1276406a58635b60a4b7af783082f7717c5d31bd6205f3', 'calibration.py': '01dae7037ea23c30530c6e665b5cd998cb1cecf70d0f9767dd8090ae7c365ba2', 'policy.py': '2977dba83eaa3e4b6e07b8e2e97be975d30db6b01bf69757f1fbf9dfc82a237a', 'training_checkpoint.py': 'dd61fa9af2fa9b078d301e3429bd9ca5e53c4f6abfea764d168212433b78291f', 'resume.py': '51c579d184b2462dfd96582beb69a4b05e3b1896d7e50f25cc5ee9988230c2ce', 'tier1_harness.py': '5be21011eeb9d95a87c04f7d9958f39a657d42300ae4e51ff93d2497c0be8ffb', 'stage0_3d_runners.py': '18433c1733f7add2b355864f55aba9b4917be9f1c685e193acfc26791b92b7d0'}
def verify_modules():
    import importlib
    records={}
    for name,digest in EXPECTED.items():
        src=(COMMON if name in ('tier1_harness.py','stage0_3d_runners.py') and ROOT!=REPO else ROOT)/name
        assert src.is_file() and sha(src)==digest,src
    assert all(Path(p).is_absolute() and p in sys.path and p in os.environ['PYTHONPATH'].split(os.pathsep) for p in paths)
    for name,apis in dict(stage0_3d_runners=[],tier1_harness=["assert_arm_parity","assert_zero_t0_leakage"],
            preflight=["main"],world=["WM","Data"],policy=["optimize","evaluate"],resume=["fit","regression"],
            training_checkpoint=["run_training","supervise_training"],diagnose=["gates"],calibration=["crossfit"],assets=["fetch"]).items():
        mod=importlib.import_module(name)
        p=Path(mod.__file__).resolve()
        assert all(callable(getattr(mod,k,None)) for k in apis),name
        if name in ("tier1_harness","stage0_3d_runners"):
            assert p.parent==(COMMON if ROOT!=REPO else ROOT) and sha(p)==EXPECTED[p.name],p
        else:assert p==ROOT/(name+".py"),p
        records[name]=dict(path=str(p),sha256=sha(p),apis=apis)
    package=Path(importlib.import_module('experiments.common.tier1_harness').__file__).resolve()
    assert package==COMMON/'tier1_harness.py' and sha(package)==PUBLIC,package
    records['experiments.common.tier1_harness']=dict(path=str(package),sha256=sha(package))
    return records
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ.update(PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
PROBE="""import sys,json,platform
assert sys.version_info>=(3,10)
import torch,numpy,training_checkpoint
d=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=numpy.__version__,cuda=torch.cuda.is_available() and torch.cuda.device_count()==1)
try:
    import mujoco,gymnasium,h5py
    from compatible_entry import verify_modules
    d["modules"]=verify_modules()
    import os
    d.update(pythonpath=os.environ["PYTHONPATH"].split(os.pathsep),exe=sys.executable)
    d.update(mujoco=mujoco.__version__,gymnasium=gymnasium.__version__,h5py=h5py.__version__)
    assert (4,0)>tuple(map(int,d['mujoco'].split('.')[:2]))>=(3,2) and int(d['gymnasium'].split('.')[0])>=1
    for task in ('Hopper-v5','Walker2d-v5'):gymnasium.make(task).close()
    d['ready']=True
except Exception as e:d.update(ready=False,error=type(e).__name__+" "+str(e)[:300])
print(json.dumps(d))"""
REQ={'mujoco':'mujoco>=3.2,<4','gymnasium':'gymnasium>=1.0','glfw':'glfw','h5py':'h5py','OpenGL':'PyOpenGL',
     'absl':'absl-py','etils':'etils','importlib_resources':'importlib_resources','zipp':'zipp','fsspec':'fsspec',
     'cloudpickle':'cloudpickle','farama_notifications':'farama-notifications','imageio':'imageio','PIL':'Pillow'}
def clean(x):return re.sub(r'https?://\S+','<url>',x[-1000:])
def call(cmd,timeout):
    try:
        r=subprocess.run(cmd,capture_output=True,text=True,errors='replace',timeout=timeout,cwd=ROOT)
        return r.returncode,r.stdout if not r.returncode else clean(r.stdout+r.stderr)
    except Exception as e:return -1,str(e)[:300]
def choose(log,local=False):
    paths=[sys.executable] if local else [sys.executable,*[shutil.which('python3.'+str(i)) for i in (13,12,11,10)]]
    valid=[]
    def probe(py):
        rc,s=call([py,'-B','-c',PROBE],50)
        d=json.loads(s.splitlines()[-1]) if not rc else dict(error=s)
        log.append(dict(path=py,**d))
        if d.get('cuda') or (local and 'torch' in d):
            valid.append(py)
            return d.get('ready')
    for py in dict.fromkeys(p for p in paths if p):
        if probe(py):return py
    if local or not valid:raise RuntimeError('compatible interpreter unavailable')
    py=valid[0]
    check="""import json,importlib.util as u
req=[v for k,v in %r.items() if u.find_spec(k) is None]
for mod,limit,spec in [('mujoco',(3,2),'mujoco>=3.2,<4'),('gymnasium',(1,0),'gymnasium>=1.0')]:
    try:
        v=tuple(map(int,__import__(mod).__version__.split('.')[:2]))
        assert v>=limit and (mod!='mujoco' or v<(4,0))
    except Exception:req.append(spec)
print(json.dumps(list(dict.fromkeys(req))))"""%REQ
    rc,s=call([py,'-B','-c',check],25)
    if rc:raise RuntimeError(s)
    req=json.loads(s.splitlines()[-1])
    for mirror in [[],['--index-url','https://pypi.org/simple']]:
        if not req:break
        cmd=[py,'-m','pip','install','--target',str(ROOT/'deps'),'--no-deps','--only-binary=:all:','--disable-pip-version-check','--timeout','12','--retries','1',*mirror,*req]
        rc,s=call(cmd,110)
        log.append(dict(rc=rc,packages=req,log=clean(s)))
        if not rc and probe(py):return py
    raise RuntimeError('isolated compatibility check failed')
def cpu():
    import resource
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+r.ru_utime+r.ru_stime
def supervise(file):
    assert verify_modules()==json.loads(os.environ['NV_RUNTIME'])['modules']
    import resume as ck
    start=float(os.environ['NV_START'])
    home=Path(os.environ['NV_HOME'])
    cancelled=False
    def stop(sig,frame):
        nonlocal cancelled
        cancelled=True
        raise SystemExit(128+sig)
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP,signal.SIGXCPU):signal.signal(sig,stop)
    def remaining():
        os.environ['NV_PRIOR_CPU']=str(cpu())
        return cpu()<5890 and time.time()+300<float(os.environ['NV_DEADLINE'])
    remaining()
    rc=ck.cp.supervise_training([sys.executable,'-B','-u',str(ROOT/'run.py'),str(file)],home/'control',*ck.anchor(),
        remaining_budget=remaining,cancelled=lambda:cancelled)
    if rc:raise RuntimeError('child exit '+str(rc))
if __name__=='__main__':
    file=Path(sys.argv[1])
    log=[]

    if sys.argv[1]=='--test':
        py=choose(log,True)
        write(ROOT/'runtime_test.json',dict(local=True,trials=log,cpu_seconds=time.process_time()))
        print('ready',log[-1]['modules']['tier1_harness']);sys.exit()
    try:
        if len(sys.argv)==2:
            start=time.time()
            home=Path.home()/'.auto_research_private'/'NV504-10-general-execution-0021-ff4d841b58'/'a1_87de6a22'
            home.mkdir(mode=0o700,parents=True,exist_ok=False)
            assert shutil.disk_usage(home).free>2*1024**3
            py=choose(log)
            deadline=min(start+5460,1798185600)
            assert deadline-time.time()>5155+110,'insufficient time for remaining comparison'
            os.environ.update(NV_HOME=str(home),NV_DEADLINE=str(deadline),NV_START=str(start),
                NV_RUNTIME=json.dumps(log[-1]),NV_LOG=json.dumps(log),NV_PREP=json.dumps(dict(wall=time.time()-start,cpu=cpu())))
            os.execv(py,[py,'-B','-u',str(ROOT/'compatible_entry.py'),str(file),'supervise'])
        else:
            supervise(file)
    except Exception:
        if file.exists():raise
        write(file,dict(status='infrastructure',request='NV504-10-general-execution-0021-ff4d841b58',trials=log or json.loads(os.getenv('NV_LOG','[]')),
            attempt='a1_87de6a22',packet='8a4f18b44506158f3401c6b84f9f4e754109c76e3f353f059493d3dc1761fa8d',error=traceback.format_exc()[-2200:],wall_seconds=time.time()-float(os.environ.get('NV_START',globals().get('start',time.time()))),
            cpu_seconds=cpu(),timings=[],summary={}))
    else:
        data=json.loads(file.read_bytes())
        data.update(preparation=json.loads(os.environ['NV_PREP']),parent_finalized=True)
        data.update(cpu_seconds=cpu(),wall_seconds=time.time()-float(os.environ['NV_START']))
        write(file,data)
