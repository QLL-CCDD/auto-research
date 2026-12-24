from assets import ROOT as W,Path,sha,json,write
import assets,sys,time,tempfile,shutil,os,io,subprocess,ctypes
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import urlsplit
base=Path(sys.argv[1]).resolve()
q=Path(sys.argv[2]).resolve()
def read(n):return json.loads((W/n).read_bytes())
report=dict(reproduced=len(read('binding.json')['legacy_fault']),module=sha(W/'assets.py'),guard=sha(W.with_name(W.name[:-4]+'0016')/'transfer_guard.patch'))
assert report['reproduced']==12
with tempfile.TemporaryDirectory(dir=W) as tmp,patch.object(assets,'ROOT',Path(tmp)):
    root=Path(tmp)
    calls=[]
    def bad(req,timeout):
        assert req.full_url.startswith('https://huggingface.co/')
        calls.append(req.full_url)
        raise URLError('fault')
    with patch('urllib.request.urlopen',bad):
        try:assets.fetch([])
        except RuntimeError as e:report['guarded_error']=str(e)
        else:raise AssertionError
    assert len(calls)==3 and all(x.endswith('metadata.json') for x in calls)
    report['guarded_attempts']=len(calls)
    with patch.dict(os.environ,NV_DEADLINE=str(time.time()+5250)),patch('urllib.request.urlopen',bad):
        try:assets.fetch([])
        except TimeoutError:pass
        else:raise AssertionError
    assert len(calls)==3
    report['remaining_guard']=True
    calls=[]
    class Stream:
        def __init__(self,path,offset):
            self.f=path.open('rb');self.f.seek(offset);self.interrupt=path.suffix=='.hdf5' and not offset
            self.status=206 if offset else 200
            self.headers={'Content-Range':f'bytes {offset}-{path.stat().st_size-1}/{path.stat().st_size}'}
        def __enter__(self):return self
        def __exit__(self,*args):self.f.close()
        def read(self,n):
            if self.interrupt and self.f.tell()>=1048576:raise TimeoutError('transfer')
            return self.f.read(n)
    def stream(req,timeout):
        u=urlsplit(req.full_url); t=u.path.split('/')[-4];name=u.path.split('/')[-1]
        assert u.netloc=='huggingface.co' and assets.COMMIT in u.path and t in assets.TASKS
        offset=int(req.get_header('Range','bytes=0-')[6:-1])
        calls.append([t,name,offset])
        return Stream(base/(t+'_'+name),offset)
    with patch('urllib.request.urlopen',stream):assets.fetch([])
    assert sum(c[-1]==1048576 for c in calls)==2
    report['resumed']=calls
    report['verified']={}
    report['rejections']=[]
    for t in assets.TASKS:
        for n in ['metadata.json','main_data.hdf5']:
            f=root/(t+'_'+n)
            report['verified'][f.name]=sha(f)
            assert assets.valid(f,t)
            with patch.object(assets,'sha',return_value='a'*64):
                assert not assets.valid(f,t)
            report['rejections'].append(f.name)
    with patch('urllib.request.urlopen',side_effect=AssertionError):assets.fetch([])
cpu=0
with tempfile.TemporaryDirectory(dir=W) as tmp:
    helper=Path(tmp)/'tier1_harness.py'
    canonical='experiments/common/tier1_harness.py'
    shutil.copyfile(canonical,helper)
    args=read('dry_args.json')
    args[args.index(canonical)]=helper.relative_to(Path.cwd()).as_posix()
    report['common_dry']=[]
    for case in ['identical','mismatch']:
        if case=='mismatch':
            with helper.open('ab') as f:f.write(b'\n# mismatch negative control\n')
        cmd=[sys.executable,'-B','-X','utf8',str(q/'run_remote_experiment.py'),*args,'--node','colab-g1','--dry-run']
        p=subprocess.Popen(cmd,text=True,encoding='utf8',errors='replace',stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        stdout,stderr=p.communicate(timeout=90)
        u,k,b,e=[ctypes.c_ulonglong() for _ in range(4)]
        assert ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(int(p._handle)),*[ctypes.byref(v) for v in (b,e,k,u)])
        cpu+=(u.value+k.value)*1e-7
        report['common_dry'].append(dict(case=case,rc=p.returncode,stderr=stderr[-650:]))
        if case=='identical':
            assert not p.returncode,stderr
            result=json.loads(stdout.splitlines()[-1])
            assert result['preflight']=='PASS_STRICT' and result['uploads'].count('tier1_harness.py')==1
            report['common_dry'][-1].update(uploads=result['uploads'],preflight=result['preflight'])
        else:assert p.returncode and 'sha256 mismatch' in stderr,stderr
report.update(passed=True,children_cpu=cpu)
write(W/'transfer_regression.json',report)
print(report['verified'],[r['rc'] for r in report['common_dry']])