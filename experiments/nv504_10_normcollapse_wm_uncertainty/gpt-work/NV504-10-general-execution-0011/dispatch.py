import sys,os,subprocess,time,json,ast
from assets import ROOT,sha,write,Path
w=ROOT.relative_to(Path.cwd()).as_posix()
controller=Path(sys.argv[1]).resolve()
q=Path(sys.argv[2]).resolve()
key='NV504-10-general-execution-0011-dfcaf872f5'
assert os.getenv('CODEX_GENERAL_GPU_REQUEST')==key and os.getenv('CODEX_GENERAL_GPU_ATTEMPT')=='a1_510dff8b'
def read(p):return json.loads(p.read_bytes())
assert os.environ['AUTO_RESEARCH_MODE']=='explore'
for name in ('scope.json','novelty_audit_log.json','seed_manifest_v2.json'):
    assert sha(ROOT/name)==sha(ROOT.parents[1]/name)
assert sha(ROOT/'training_checkpoint.py')==sha(controller/'training_checkpoint.py')
assert read(ROOT/'preflight.json')['status']=='METADATA_CHECK_ONLY'
assert read(ROOT/'gate_test.json')['passed'] and read(ROOT/'checkpoint_test.json')['matched']
assert read(ROOT/'runtime_test.json')['trials'][-1]['ready']
assert any(read(p)['passed'] for p in ROOT.glob('smoke_*.json'))
for t in ['hopper','walker2d']:
    assert sha(ROOT/(t+'_episode_map.json'))==sha(ROOT.with_name(ROOT.name[:-4]+'0008')/(t+'_episode_map.json'))
for p in ROOT.glob('*.py'):ast.parse(p.read_text('utf8'))
extra='run assets preflight world diagnose calibration policy training_checkpoint resume'.split()
args=['--task',key,'--dir',w,'--script',w+'/compatible_entry.py','--stage','probe','--remote-json','nv504_10_b1.json','--local-json',w+'/harvest.json','--script-args','{out}','--remote-timeout','6000','--remote-cpu-limit','6400','--max-wait','6400','--vram-mib','7600','--l40s-resource','exclusive','--require-key','status']
for p in extra:args.extend(['--extra-upload',w+'/'+p+'.py'])
submit=[sys.executable,'-B','-X','utf8',str(controller/'general_gpu_resume.py'),'submit-once','--lane','gpt','--topic','NV504-10','--note',key,'--stage','probe','--est-gpuh','1.776','--cid','NV504','--node','auto','--needs','mujoco,gymnasium','--timing','--substage','0a','--suite','minari','--plan-version','v2','--priority','40','--vram-mib','7600','--',*args]
def call(cmd):
    t=time.monotonic()
    r=subprocess.run(cmd,capture_output=True,encoding='utf8',errors='replace')
    z=dict(rc=r.returncode,out=r.stdout,err=r.stderr,wall=time.monotonic()-t)
    print(z,flush=True)
    return z
inputs={p.name:sha(p) for p in ROOT.glob('*.py')}
if sys.argv[3]=='dry':
    r=call([sys.executable,'-B','-X','utf8',str(q/'run_remote_experiment.py'),*args,'--node','4090-D','--dry-run'])
    if r['rc']:
        write(ROOT/('dry_failed_'+str(time.time_ns())+'.json'),r)
        sys.exit(1)
    x=json.loads(r['out'].strip().splitlines()[-1])
    assert x['preflight']=='PASS_STRICT' and x['remote_hard_stop'] and all(p.endswith('.py') for p in x['uploads'])
    estimate=dict(runtime_download_id=600,checkpoint=155,fit_replay=650,diagnosis=600,calibration=450,actor_selection=1900,closed_loop=1100,pack=300)
    assert sum(estimate.values())<5890
    write(ROOT/'dispatch.json',dict(dry=x,estimate_seconds=estimate,queue_margin=393.6,local_cpu_reserve=622,
        basis='12 K5 fits, 132 actor cells, 2 lambdas, 60 updates, 300 samples/update. Diagnostic gates first. 6000s group wall, 6400s CPU.',inputs=inputs,argv=submit,cpu_seconds=time.process_time()))
elif sys.argv[3]=='submit':
    previous=read(ROOT/'dispatch.json')
    assert previous['argv']==submit and previous['inputs']==inputs
    assert not (ROOT/'submit.json').exists() and not (ROOT/'harvest.json').exists()
    write(ROOT/'submit.json',call(submit))