import json,time,hashlib,sys,os,shutil
from pathlib import Path
W=Path(__file__).resolve().parent
P=W.with_name(W.name[:-4]+'0016')
packet,controller=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_bytes())
j=obj(packet)
a=obj(packet.with_name('start.json'))
assert sha(packet)=='8a4f18b44506158f3401c6b84f9f4e754109c76e3f353f059493d3dc1761fa8d'
assert a['request']==j['request_id']==os.environ['CODEX_GENERAL_GPU_REQUEST']
assert a['attempt']==os.environ['CODEX_GENERAL_GPU_ATTEMPT']=='a1_87de6a22' and a['event']==j['event']
assert W==Path(j['workdir']).resolve() and j['task'] in obj(Path(j['plan']['path']))['tasks'] and j['task']['id']==a['item']
assert j['budget']==dict(cpu_seconds=6349,gpu_hours=1.6)
verified=[]
for r in [j['plan'],j['planning_receipt'],*j['prior_artifacts']]:
    p=Path(r['path'])
    try:s=sha(p)
    except PermissionError:
        assert p.name=='harvest.json'
        p=p.with_name('verified_receipt.json')
        s=sha(p)
    assert s==r['sha256'],p
    verified.append(dict(path=p.as_posix(),sha256=s))
old=obj(P/'dispatch.json')['inputs']
assert all(sha(P/p)==s for p,s in old.items())
assert sha(controller/'training_checkpoint.py')==old['training_checkpoint.py']
common=Path('experiments/common/tier1_harness.py')
assert sha(common)==obj(P/'binding.json')['public']
for f in ('seed_manifest_v2.json','scope.json','novelty_audit_log.json'):
    assert sha(P/f)==sha(W.parents[1]/f)
    if not (W/f).exists():shutil.copyfile(P/f,W/f)
    assert sha(W/f)==sha(P/f)
assert sha(W/'seed_manifest_v2.json')=='abe36b9fcc32dda0f9784fa76f315defe337c7502f363b056c35a36d5a6640e5'
for f in 'calibration diagnose gate_test layouts meter policy preflight smoke training_checkpoint world'.split():
    n=f+'.py'
    if not (W/n).exists():shutil.copyfile((controller if f=='training_checkpoint' else P)/n,W/n)
    assert sha(W/n)==old[n]
assert obj(P/'transfer_regression.json')['reproduced']['attempts']==12
from unittest.mock import patch
import tempfile,urllib.request,urllib.error
log=[]
with tempfile.TemporaryDirectory(dir=W) as tmp:
    ns=dict(__file__=str(Path(tmp)/'assets.py'),__name__='offline')
    exec((P/'assets.py').read_text('utf8'),ns)
    with patch('urllib.request.urlopen',side_effect=urllib.error.URLError('offline')):
        try:ns['fetch'](log)
        except AssertionError:pass
assert len(log)==12 and sum(e['url'].endswith('hdf5') for e in log)==6
binding=dict(request=a['request'],attempt=a['attempt'],event=a['event'],packet=sha(packet),token_sha256=a['token_sha256'],prior=verified,old=old,public=sha(common),controller=sha(controller/'general_gpu_resume.py'),legacy_fault=log,previous=obj(P/'accounting.json')['cumulative_known'],cpu_seconds=time.process_time())
temp=W/'binding.tmp'
temp.write_text(json.dumps(binding,indent=1),encoding='utf8')
temp.replace(W/'binding.json')
print('verified',len(verified),binding['previous'])