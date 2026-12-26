"""Read-only task-specific reconciliation after GPUQ_WAIT_TIMEOUT."""
from base import *
import datetime
os.chdir(root)
qdir=Path(sys.argv[1])
attempt=Path(sys.argv[2])
sub=json.loads((attempt/'gpu-submission.json').read_text(encoding='utf8'))
pending=read('measurement.json.pending')
assert pending['task']==P['request_key']==sub['task']
assert sub['attempt']==P['attempt_id'] and sub['id']=='T0233'
q,=[r for r in json.loads((qdir/'gpu_tasks.json').read_text(encoding='utf-8-sig'))['tasks'] if r.get('argv_task')==P['request_key']]
assert q['codex_general']['payload_sha256']==sub['payload_sha256'] and q['id']==sub['id']
sys.path.insert(0,str(qdir))
import colab_remote as g
job=pending['job']
repo=root.parents[3]
refs=g._git(repo,['ls-remote','--heads','origin','refs/heads/colab-jobs/'+job,'refs/heads/colab-results/'+job],remote_op=True,check=True,timeout=30)
refrows={line.split()[1]:line.split()[0] for line in refs.stdout.decode().splitlines()}
sha1=refrows['refs/heads/colab-jobs/'+job]
spec=json.loads(g._git(repo,['show',sha1+':colab_bridge/jobs/'+job+'/job.json']).stdout)
assert spec['source_sha']==pending['source_sha']
cmd=spec['run_cmd']
assert '11900' in cmd and '14700' in cmd
stamp=time.time()
local={k:read(k+'.json')['cpu'] for k in ['local','initial_check','regression','gate','packed']}
slots=[k for k in ['id','status','attempts','node','started_at','created_at','remote_job_id','attempt_records','history','reconcile_needed','resume_attempt','est_gpuh','result_sha256'] if k in q]
info=dict(timestamp=datetime.datetime.fromtimestamp(stamp).astimezone().isoformat(),wait="GPUQ_WAIT_TIMEOUT id=T0233",queue={k:q[k] for k in slots},
    remote=pending,refs=refrows,timeout_min=spec['timeout_min'],process_limits=[11900,14700],original_dispatch_elapsed_s=stamp-q['history'][0]['at'],
    local_measured_cpu=local,local_measured_cpu_total=sum(local.values()),result_exists=Path('measurement.json').is_file(),
    pending_remote_result='refs/heads/colab-results/'+job not in refrows,remote_cpu_s=None,gpuh=None)
save('reconciliation.json',info)
print(info)

