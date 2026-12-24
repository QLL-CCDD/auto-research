from pathlib import Path
import hashlib,json,sys,time,shutil
W=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
packet=Path(sys.argv[1])
assert sha(packet)=='4fcf8e9f6ee773e069b2fbd65f991e9cc0dfe4ef737f7308633ad41526fa9bc9'
j=json.loads(packet.read_bytes())
assert W==Path(j['workdir']).resolve()
assert j['task'] in json.loads(Path(j['plan']['path']).read_bytes())['tasks']
verified=[];unreadable=[]
for ref in [j['plan'],j['planning_receipt'],*j['prior_artifacts']]:
    p=Path(ref['path'])
    try:assert sha(p)==ref['sha256'],p
    except PermissionError:
        assert p.name=='harvest.json' and sha(p.with_name('verified_receipt.json'))==ref['sha256']
        unreadable.append(p.name)
    verified.append(ref)
old=W.with_name(W.name[:-4]+'0008')
names='assets.py preflight.py world.py run.py calibration.py policy.py diagnose.py smoke.py extract.py seed_manifest_v2.json novelty_audit_log.json scope.json hopper_episode_map.json walker2d_episode_map.json'.split()
for f in names:
    assert not (W/f).exists()
    assert any(Path(x['path']).resolve()==old/f for x in verified)
    shutil.copyfile(old/f,W/f)
shutil.copyfile(Path(sys.argv[2])/'training_checkpoint.py',W/'training_checkpoint.py')
from assets import write
receipt=json.loads((old/'verified_receipt.json').read_bytes())
failure=receipt['installation'][0]
assert failure['rc']==1 and 'No matching distribution found for mujoco==3.2.3' in failure['log']
assert "mujoco.__version__=='3.2.3'" in (W/'preflight.py').read_text('utf8')
assert '(3,12)' in (old/'compatible_entry.py').read_text('utf8')
write(W/'binding.json',dict(packet=sha(packet),prior=verified,verified_copy_for=unreadable,base=names,failure=failure,cpu_seconds=time.process_time()))