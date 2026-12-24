from assets import ROOT,write,json
import sys,subprocess,time
src=ROOT.with_name(ROOT.name[:-4]+'0008')
old=json.loads((src/'wheel_test_1798094810847613400.json').read_bytes())['runs'][0]
assert old['rc']==1 and old['abi']=='313'
trial=[]
for relaxed in [False,True]:
    cmd=old['cmd'][:]
    if relaxed:
        cmd[cmd.index('mujoco==3.2.3')]='mujoco>=3.2,<4'
        cmd[cmd.index('gymnasium==1.2.3')]='gymnasium>=1.0'
    r=subprocess.run(cmd,timeout=100,text=True,capture_output=True)
    trial.append(dict(rc=r.returncode,relaxed=relaxed,log=(r.stdout+r.stderr)[-900:]))
    print(trial[-1])
write(ROOT/'versions_test.json',dict(abi='cp313',trials=trial,cpu_seconds=time.process_time()))