from base import *
import subprocess
files='probe.py fit.py checks.py evaluate.py world.py base.py lewm.py upstream_LICENSE tier1_harness.py training_checkpoint.py protocol.json data.json fiberlawm_seed_partition.json evaluation.zip packed.json'.split()
for f in files:
    if f.endswith('.py'):compile((root/f).read_bytes(),f,'exec')
assert sha(root/'evaluation.zip')==read('packed.json')['sha']
save('manifest.json',{f:sha(root/f) for f in files})
parts='experiments/nv501_14_fiberlawm_jepa'
w=parts+'/gpt-work/'+root.name+'/'
task=P['request_key']
cmd=['--task',task,'--dir',parts,'--script',w+'probe.py','--stage','probe','--remote-json','measurement.json','--local-json',w+'measurement.json','--script-args','{out}','--vram-mib','16000','--l40s-resource','exclusive','--remote-timeout',str(P['wall']),'--remote-cpu-limit',str(P['cpu']),'--max-wait','12240','--require-key','status']
for f in files[1:]+['manifest.json']:cmd+=['--extra-upload',w+f]
submit=['submit-once','--lane','gpt','--topic',P['topic'],'--note',task,'--stage','probe','--est-gpuh','3.4','--timing','--vram-mib','16000','--needs','gymnasium,mujoco,torch','--','--task',task]+cmd[2:]
save('argv.json',submit)
plan=32*10*(.145+.495)*1.6
estimate=(4400*.195+95)*7+(plan+65)*5+55*2
save('estimate.json',dict(source='experiments/nv501_11_planrec_jepa/gpt-work/NV501-11-general-execution-0009/reuse.json#arms.Vanilla,train',train_per_step_s=.195,per_arm_io_s=95,plan_s_per_arm=plan,sim_s_per_arm=65,diagnostics_per_T_s=55,training_evaluation_s=estimate,launch_preflight_s=600,hard_wall_s=P['wall'],cpu_s=P['cpu'],total_est_gpuh=(estimate+600)/3600,all_steps=30800,trials=320))
assert estimate+600<P['wall']-180
print('matrix',estimate,flush=True)
out=subprocess.run([sys.executable,'-B','-X','utf8',str(root.parents[4]/'offline-queue/run_remote_experiment.py'),'--dry-run',*cmd],capture_output=True,encoding='utf8')
save('dry.json',dict(code=out.returncode,stdout=out.stdout,stderr=out.stderr))
print(out.returncode,out.stdout[-850:],out.stderr[-650:])

