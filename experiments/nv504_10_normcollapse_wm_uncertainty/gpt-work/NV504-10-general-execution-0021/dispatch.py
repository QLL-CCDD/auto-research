import sys,os,subprocess,time,json,ast
from assets import ROOT,sha,write,Path
w=ROOT.relative_to(Path.cwd()).as_posix()
controller=Path(sys.argv[1]).resolve()
q=Path(sys.argv[2]).resolve()
key='NV504-10-general-execution-0021-ff4d841b58'
assert os.getenv('CODEX_GENERAL_GPU_REQUEST')==key and os.getenv('CODEX_GENERAL_GPU_ATTEMPT')=='a1_87de6a22'
def read(p):return json.loads(p.read_bytes())
assert os.environ['AUTO_RESEARCH_MODE']=='explore'
for name in ('scope.json','novelty_audit_log.json','seed_manifest_v2.json'):
    assert sha(ROOT/name)==sha(ROOT.parents[1]/name)
assert sha(ROOT/'training_checkpoint.py')==sha(controller/'training_checkpoint.py')
assert read(ROOT/'preflight.json')['status']=='METADATA_CHECK_ONLY'
assert read(ROOT/'gate_test.json')['passed'] and read(ROOT/'checkpoint_test.json')['matched']


for t in ['hopper','walker2d']:
    assert sha(ROOT/(t+'_episode_map.json'))==sha(ROOT.with_name(ROOT.name[:-4]+'0008')/(t+'_episode_map.json'))
for p in ROOT.glob('*.py'):ast.parse(p.read_text('utf8'))
extra='run assets preflight world diagnose calibration policy training_checkpoint resume'.split()
args=['--task',key,'--dir',w,'--script',w+'/compatible_entry.py','--stage','probe','--remote-json','nv504_10_b1.json','--local-json',w+'/harvest.json','--script-args','{out}','--remote-timeout','5550','--remote-cpu-limit','5990','--max-wait','6400','--vram-mib','7600','--l40s-resource','exclusive','--require-key','status']
for p in extra:args.extend(['--extra-upload',w+'/'+p+'.py'])
args.extend(['--extra-upload','experiments/common/tier1_harness.py'])
explicit={args[i+1]:sha(Path(args[i+1])) for i,a in enumerate(args) if a in ('--script','--extra-upload')}
assert list(explicit.values())[-1]==read(ROOT/'binding.json')['public']
if sys.argv[3]=='spec':
    write(ROOT/'dry_args.json',args)
    write(ROOT/'upload_spec.json',explicit)
    sys.exit(0)
assert explicit==read(ROOT/'upload_spec.json')
assert {**explicit,'experiments/common/stage0_3d_runners.py':sha(Path('experiments/common/stage0_3d_runners.py'))}==read(ROOT/'layouts.json')['uploads']
assert read(ROOT/'layouts.json')['passed'] and read(ROOT/'runtime_test.json')['trials'][-1]['ready']
assert any(read(p)['passed'] for p in ROOT.glob('smoke_*.json'))
submit=[sys.executable,'-B','-X','utf8',str(controller/'general_gpu_resume.py'),'submit-once','--lane','gpt','--topic','NV504-10','--note',key,'--stage','probe','--est-gpuh','1.600','--cid','NV504','--node','colab-g1','--needs','torch,gymnasium','--timing','--substage','0a','--suite','minari','--plan-version','v2','--priority','40','--vram-mib','7600','--',*args]
import ctypes
children=0
def call(cmd):
    global children
    t=time.monotonic()
    p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',errors='replace')
    stdout,stderr=p.communicate()
    r=subprocess.CompletedProcess(cmd,p.returncode,stdout,stderr)
    u,k,b,e=[ctypes.c_ulonglong() for _ in range(4)]
    assert ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(int(p._handle)),*[ctypes.byref(v) for v in (b,e,k,u)])
    children+=(u.value+k.value)*1e-7
    z=dict(cpu_seconds=children+time.process_time(),rc=r.returncode,out=r.stdout,err=r.stderr,wall=time.monotonic()-t)
    print(z if r.returncode else (r.returncode,r.stdout[:130]),flush=True)
    return z
inputs={p.name:sha(p) for p in ROOT.glob('*.py')}
if sys.argv[3]=='dry':
    regression=read(ROOT/'transfer_regression.json')
    assert regression['passed'] and regression['module']==sha(ROOT/'assets.py')
    estimate=dict(runtime_download_id=600,checkpoint=155,fit_replay=650,diagnosis=600,calibration=450,actor_selection=1900,closed_loop=1100,pack=300)
    assert sum(estimate.values())==5755
    estimate['runtime_download_id']=195
    assert sum(estimate.values())==5350
    sys.path.insert(0,str(q))
    import gpu_queue as queue
    cfg=queue.config()
    cap=queue.node_capability_info('colab-g1',cfg)
    assert queue.check_needs('colab-g1',['torch','gymnasium'],cfg)[0]
    history=[(v['id'],v['status'],v.get('node'),v.get('argv_task')) for v in queue.load()['tasks'] if v.get('topic')=='NV504-10']
    assert all(v[3]!=key for v in history)
    second=call([sys.executable,'-B','-X','utf8',str(q/'run_remote_experiment.py'),*args,'--node','colab-g1','--dry-run'])
    assert second['rc']==0,second
    y=json.loads(second['out'].strip().splitlines()[-1])
    assert y['node']=='colab-g1' and 'start_new_session' in y['remote_cmd'] and 'killpg' in y['remote_cmd']
    for z in (y,):
        assert z['preflight']=='PASS_STRICT' and z['remote_hard_stop'] and z['remote_cpu_limit_s']==5990 and z['remote_timeout_s']==5550
        assert z['uploads'].count('tier1_harness.py')==1 and set(z['uploads'])=={Path(f).name for f in explicit}|{'stage0_3d_runners.py'}
    costs={p.name:read(p)['cpu_seconds'] for p in ROOT.glob('meter_*.json')}
    costs.update({n:read(ROOT/n)['cpu_seconds'] for n in ['binding.json','layouts.json']})
    costs.update({p.name:read(p)['cpu_seconds'] for p in ROOT.glob('layouts_failed_*.json')})
    costs['transfer_children']=regression['children_cpu']
    costs['dry']=children+time.process_time()
    assert sum(costs.values())+5990+100<=6349,costs
    write(ROOT/'dispatch.json',dict(history=history,capability=cap,isolated_dependencies='mujoco>=3.2,<4 checked inside entry before replay',g1=y,explicit=explicit,local_costs=costs,estimate_seconds=estimate,queue_margin=180,local_cpu_reserve=359,harvest_reserve=100,inner_deadline=5460,stage_stop=5350,final_margin=90,
        basis='12 K5 fits, 132 actor cells, 2 lambdas, 60 updates, 300 samples/update. Diagnostic gates first. 5550s group wall, 5990s CPU.',inputs=inputs,argv=submit,cpu_seconds=time.process_time()))
elif sys.argv[3]=='submit':
    previous=read(ROOT/'dispatch.json')
    assert sum(previous['local_costs'].values())+5990+100<=6349
    assert previous['argv']==submit and previous['inputs']==inputs
    assert not (ROOT/'submit.json').exists() and not (ROOT/'harvest.json').exists()
    assert sha(controller/'general_gpu_resume.py')==read(ROOT/'binding.json')['controller']
    assert sha(q/'run_remote_experiment.py')==read(ROOT/'layouts.json')['runner']
    assert sha(q/'colab_remote.py')==read(ROOT/'layouts.json')['g1']
    assert time.time()+5760<1798185600
    write(ROOT/'submit.json',call(submit))
