"""Single-process managed entry. Only the runner may start this file."""
from pathlib import Path
import time, sys, json, zipfile, io, os, importlib.util, subprocess, traceback, resource
t0=time.monotonic()
base=Path(__file__).resolve().parent
target=base/'vendor'
out=Path(os.environ.get('OUT_DIR','.'))/'observations.json'
meta={'request':'NV501-08-general-execution-0012-f5fd44d30c','python':sys.version,
      'gpu_visible':os.getenv('CUDA_VISIBLE_DEVICES'),'wheels':[]}
def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+r.ru_utime+r.ru_stime

# Bounded, serial setup. Never import an unverified preinstalled dm_control.
import hashlib, shutil, urllib.request, importlib.metadata, importlib.machinery
DM="dm_control-1.0.30-py3-none-any.whl"
DM_SHA="e66dc23ef1e4e8aef054de3857bcb7e9fad260f495ba4b6445b325d2b90e976a"
def pinned_dm():
    cache=base/"pinned"
    cache.mkdir(exist_ok=True)
    wheel=cache/DM
    for src in [wheel,Path('/root/gpufree-data/pydeps')/DM,Path('/root/gpufree-data')/DM]:
        if src.is_file() and hashlib.sha256(src.read_bytes()).hexdigest()==DM_SHA:
            wheel=src
            break
    else:
        req=cache/'requirements.txt'
        req.write_text('dm-control==1.0.30 --hash=sha256:'+DM_SHA+'\n',encoding='utf8')
        subprocess.run([sys.executable,'-m','pip','download','--dest',str(cache),'--no-deps',
                        '--disable-pip-version-check','--only-binary=:all:','--require-hashes',
                        '--timeout','20','--retries','1','-r',str(req)],timeout=135,check=True)
    meta.update(dm_wheel=wheel.name,dm_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest())
    if meta['dm_sha256']!=DM_SHA:raise ValueError("dm_control digest mismatch")
    with zipfile.ZipFile(wheel) as archive:archive.extractall(target)
    importlib.invalidate_caches()
    meta['dm_version']=importlib.metadata.version('dm-control')
    if meta['dm_version']!='1.0.30' or Path(importlib.util.find_spec('dm_control').origin).parent!=target/'dm_control':
        raise ImportError('unverified dm_control path/version')

def pinned_weight(checkpoint,expected,url,valid):
    rev=url.split('/resolve/')[1].split('/')[0]
    hf=Path(os.environ.get('HF_HOME',str(Path.home()/'.cache/huggingface')))/'hub/models--quentinll--lewm-cube'
    tmp=base/'checkpoint.tmp'
    for src in [checkpoint,hf/'blobs'/expected,hf/'snapshots'/rev/'weights.pt',
                Path('/root/gpufree-data/lewm-cube/weights.pt'),Path('/root/gpufree-data/weights.pt')]:
        if valid(src):
            if src!=checkpoint:
                shutil.copyfile(src,tmp)
                tmp.replace(checkpoint)
            meta['weights_source']='cache'
            return
    meta['weight_attempts']=[]
    for address in (url,url.replace("https://huggingface.co/","https://hf-mirror.com/")):
        meta['weight_attempts'].append(address)
        try:
            with urllib.request.urlopen(address,timeout=32) as stream:
                tmp.write_bytes(stream.read(72291426))
            if not valid(tmp):raise ValueError('pinned checkpoint size/hash mismatch')
            tmp.replace(checkpoint)
            meta['weights_source']=address
            return
        except (OSError,ValueError) as e:
            meta.setdefault('weight_errors',[]).append(type(e).__name__)
            if address!=url:raise

def load_swm_modules():
    # Import official registration, utils, spaces, Cube and LeWM directly.
    # Avoid eager registration of unused Lance datasets and expert policies.
    import p1_carrier as cube
    path=base/cube.WHEEL
    if cube.digest(path)!=cube.WHEEL_SHA:raise ValueError('invalid SWM wheel')
    folder=base/'swm_runtime'
    with zipfile.ZipFile(path) as z:z.extractall(folder)
    def namespace(name):
        spec=importlib.machinery.ModuleSpec(name,None,is_package=True)
        spec.submodule_search_locations=[str(folder.joinpath(*name.split('.')))]
        mod=importlib.util.module_from_spec(spec)
        sys.modules[name]=mod
        if '.' in name:
            parent,child=name.rsplit('.',1)
            setattr(sys.modules[parent],child,mod)
    namespace("stable_worldmodel")
    import stable_worldmodel.utils, stable_worldmodel.envs, stable_worldmodel.spaces
    namespace("stable_worldmodel.wm")
    namespace("stable_worldmodel.envs.ogbench")
    meta['swm_imports']='pinned SWM environment registry, utils, spaces, Cube and LeWM'
    meta.update(init_cpu_s=cpu(),init_wall_s=time.monotonic()-t0)
    os.environ['P1_RUNTIME']=json.dumps(meta)
    os.environ['P1_WALL']=str(max(1,int(3230-(time.monotonic()-t0))))
    os.environ['P1_CPU']=str(max(1,int(4310-cpu())))


def setup():
    sys.path.append('/root/gpufree-data/pydeps')
    sys.path.insert(0,str(target))
    os.environ.update(MUJOCO_GL='egl',HF_HUB_OFFLINE='1',PYGAME_HIDE_SUPPORT_PROMPT='1',
                      OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    py='cp%d%d'%sys.version_info[:2]
    with zipfile.ZipFile(base/'runtime.zip') as bundle:
        for name in sorted(bundle.namelist()):
            pkg,ver,tag,abi,platform=name[:-4].split('-')
            if abi not in ['abi3','none',py]: continue
            if pkg.startswith('dm_') and importlib.util.find_spec(pkg): continue
            with zipfile.ZipFile(io.BytesIO(bundle.read(name))) as wheel:
                wheel.extractall(target)
            meta['wheels'].append(name)
    for name in sorted(base.glob("*.whl")):
        if name.name.startswith("ogbench-") or (name.name.startswith("pygame-") and py in name.name):
            with zipfile.ZipFile(name) as wheel: wheel.extractall(target)
    importlib.invalidate_caches()
    pinned_dm()
    missing={'pygame':'pygame==2.6.1','pymunk':'pymunk==6.11.1','shapely':'shapely==2.0.7',
             'cv2':'opencv-python-headless<4.12','PIL':'Pillow','glfw':'glfw','OpenGL':'PyOpenGL','six':'six','requests':'requests','packaging':'packaging','charset_normalizer':'charset-normalizer','certifi':'certifi','idna':'idna','urllib3':'urllib3','pycparser':'pycparser','regex':'regex','lxml':'lxml','tree':'dm-tree',
             'wrapt':'wrapt','labmaze':'labmaze','dm_env':'dm-env',
             'absl':'absl-py','pyparsing':'pyparsing','cffi':'cffi','etils':'etils','yaml':'pyyaml',
             'filelock':'filelock','fsspec':'fsspec','tqdm':'tqdm','attrs':'attrs','scipy':'scipy'}
    packages=[v for k,v in missing.items() if importlib.util.find_spec(k) is None]
    meta['missing']=packages
    if packages:
        subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check',
            '--only-binary=:all:','--no-deps','--target',str(target),'--retries','1','--timeout','10',
            *packages],timeout=90,check=True)
        importlib.invalidate_caches()
    import torch, gymnasium, mujoco
    meta.update(torch=torch.__version__,gym=gymnasium.__version__,mujoco=mujoco.__version__,
                device=torch.cuda.get_device_name(0),cuda=torch.version.cuda)
    meta['init_cpu_s']=cpu()
    meta['init_wall_s']=time.monotonic()-t0
    os.environ['P1_WALL']=str(int(3230-meta['init_wall_s']))
    os.environ['P1_CPU']=str(int(4310-meta['init_cpu_s']))
    os.environ['P1_RUNTIME']=json.dumps(meta)
    import hashlib,urllib.request
    checkpoint=base/"weights.pt"
    expected="2839a907362f403f9136383016e91774373a295d958ae75121791f22a9fddf89"
    url="https://huggingface.co/quentinll/lewm-cube/resolve/b0747c5002e86d2ce8f3cd8178004b97524c587d/weights.pt"
    def valid(p):
        return p.is_file() and p.stat().st_size==72291425 and hashlib.sha256(p.read_bytes()).hexdigest()==expected
    pinned_weight(checkpoint,expected,url,valid)
    if not valid(checkpoint): raise ValueError("invalid weights")
    meta.update(weights_sha256=expected)
    meta.update(init_cpu_s=cpu(),init_wall_s=time.monotonic()-t0,weights_url=url)
    os.environ["P1_RUNTIME"]=json.dumps(meta)
    os.environ["P1_WALL"]=str(max(1,int(3230-meta["init_wall_s"])))
    os.environ["P1_CPU"]=str(max(1,int(4310-meta["init_cpu_s"])))
    load_swm_modules()
    import run_p1
    sys.argv=['run_p1.py','--out',str(out)]
    run_p1.main()

if __name__=='__main__':
    try:
        out.parent.mkdir(parents=True,exist_ok=True)
        setup()
    except Exception:
        err=traceback.format_exc()
        print(err,flush=True)
        if out.exists(): raise
        meta.update(status='infrastructure',matrix_complete=False,traceback=err,
                    process_cpu_seconds=cpu(),process_wall_seconds=time.monotonic()-t0)
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(meta,ensure_ascii=False),encoding='utf8')
        tmp.replace(out)