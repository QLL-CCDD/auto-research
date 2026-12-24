"""Rebuild only declared files, with no checkout or unrelated module on PYTHONPATH."""
import os,sys,subprocess,shutil,tempfile,time,json,ctypes
from assets import ROOT as W,Path,write,sha
repo=Path.cwd()
runner=Path(sys.argv[1])/'run_remote_experiment.py'
g1=runner.with_name('colab_remote.py')
common=repo/'experiments/common/tier1_harness.py'
spec=json.loads((W/'upload_spec.json').read_bytes())
assert spec['experiments/common/tier1_harness.py']==sha(common)
helper=common.with_name('stage0_3d_runners.py')
spec[helper.relative_to(repo).as_posix()]=sha(helper)
assert len({Path(f).name for f in spec})==len(spec)
assert all(f.endswith('.py') for f in spec)
assert '_pp_items = [str(_cwd)' in runner.read_text('utf8')
assert 'core.autocrlf=input' in g1.read_text('utf8')
out=dict(snapshot='Effective files, both common modules, no local fallback. Negative case drops required harness.',uploads=spec,tests={},runner=sha(runner),g1=sha(g1))
deps=Path(sys.argv[2]).resolve()
code="""import os,sys,json,subprocess
from pathlib import Path
import compatible_entry as boot
assert all(p in sys.path and p in os.environ['PYTHONPATH'].split(os.pathsep) for p in boot.paths)
exec(boot.PROBE)"""
cpu=0
try:
    for layout,missing in [('flat',False),('g1',False),('g1',True)]:
        with tempfile.TemporaryDirectory(dir=W) as tmp:
            root=Path(tmp)
            path=root if layout=='flat' else root/W.relative_to(repo)
            for rel,digest in spec.items():
                if missing and Path(rel).name==common.name:continue
                dest=root/(Path(rel).name if layout=='flat' else rel)
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(rel,dest)
                assert sha(dest)==digest
            if layout=='flat':
                folder=root/'experiments/common'
                folder.mkdir(parents=True)
                for pkg in [folder.parent,folder]:(pkg/'__init__.py').touch()
                for source in [common,helper]:
                    os.link(root/source.name,folder/source.name)
            before=time.monotonic()
            env=dict(os.environ,PYTHONPATH=str(deps),PYTHONNOUSERSITE='1')
            proc=subprocess.Popen([sys.executable,'-B','-s','-X','utf8','-c',code],cwd=path,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            stdout,stderr=proc.communicate(timeout=130)
            u,k,b,e=[ctypes.c_ulonglong() for _ in range(4)]
            assert ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(int(proc._handle)),*[ctypes.byref(v) for v in (b,e,k,u)])
            cost=(u.value+k.value)*1e-7
            cpu+=cost
            row=dict(wall=time.monotonic()-before,cpu=cost,rc=proc.returncode,stderr=stderr[-800:])
            out['tests'][layout+('_negative' if missing else '')]=row
            assert proc.returncode==0,stderr
            d=row['probe']=json.loads(stdout.splitlines()[-1])
            print(layout,missing,d.get('ready'),d.get('error'),flush=True)
            if missing:
                assert not d['ready'] and 'tier1_harness' in d['error']
            else:
                assert d['ready'] and all(Path(p).is_absolute() for p in d['pythonpath']),d
                for name,rec in d['modules'].items():
                    src=Path(rec['path'])
                    assert src.is_relative_to(root) and rec['sha256']==spec[next(f for f in spec if Path(f).name==src.name)]
    out['passed']=True
    write(W/'runtime_test.json',dict(local=True,trials=[out['tests']['g1']['probe']]))
finally:
    out.update(cpu_seconds=cpu+time.process_time())
    write(W/('layouts.json' if out.get('passed') else 'layouts_failed_'+str(time.time_ns())+'.json'),out)
