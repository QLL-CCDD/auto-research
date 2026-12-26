from base import *
import shutil
os.chdir(root)
a=Path(sys.argv[1])
q=Path(sys.argv[2])
s=json.loads((a/'start-token.json').read_text(encoding='utf8'))
assert s['request']==P['request_key'] and s['attempt']==P['attempt_id']
assert sha(a.parents[1]/'input.json')==P['packet']
r=read('reconciliation.json')
assert not Path('measurement.json').exists() and r['pending_remote_result']
assert r['queue']['resume_attempt']==r['remote']['attempt']
assert r['queue']['attempt_records'][0]['wall_s']==14453.244
log=(q/'gpu_task_logs/T0233.log').read_bytes().splitlines()
end=next(i for i,line in enumerate(log) if b'REMOTE_WAIT_FAILED' in line)
Path('T0233.log').write_bytes(b'\n'.join(log[:end+1])+b'\n')
files=['execution.md','reconciliation.json','T0233.log','protocol.json','argv.json','manifest.json','data.json','gate.json','regression.json','initial_check.json','dry.json','dry_initial.json','estimate.json','local.json','cache.py','pack.py','packed.json','seal.py','analyze.py','reconcile_pending.py','receipt.py']+list(read('manifest.json'))
prefix=root.relative_to(root.parents[3]).as_posix()+'/'
refs=[dict(path=prefix+f,sha256=sha(f)) for f in dict.fromkeys(files)]
assert all(Path(f).stat().st_size for f in files)
assert all(sha(f)==h for f,h in read('manifest.json').items())
summary='T0233 首次收果超时，队列已记 14453.244 秒墙钟并保留原作业待接续，实际费用和 Stage-0a 科学结果均未核清。'
findings=[]
def add(msg,path,severity):
    findings.append(dict(claim=msg,evidence=prefix+path,severity=severity))
add('T0233 首次等待 14400 秒后超时，rc=3，原作业仍标为 remote_pending，仅有远端任务分支，未收回测量文件，无法确认实际起训、设备利用、模型档案或退出状态。','reconciliation.json#queue.history,queue.resume_attempt,refs,result_exists','fatal')
add('队列记录 14453.244 秒，折合 4.01479 小时，已超过 3.5 GPUh 的授权时数。远端进程组配置限时 11900 秒，CPU 限额 14700 秒。两者与等候时长不能混用，实耗须由原宿主核账。已单列本机可测 CPU 166.3125 秒。','reconciliation.json#queue.attempt_records,process_limits,local_measured_cpu','major')
add('训练数据核验为 1000 条轨迹与 100 万有效步，32 个合格初态来自不同验证轨迹，另 34 条拟合和 34 条评价，正式留出未运行。','data.json#files,rows,fit,test,valid_steps,holdout_overlap','minor')
add('本机同初态首帧与五键公平检查通过，修正预测宽度后模型为 16150524 参数，重放与两种规划器小样通过，仅属实现核验。','regression.json#parity,replay,Oracle,IDM1,IDM3','minor')
add('没有可核验的闭环成功率、配对变化、IDM 预测、区间或最差实测切片，不能判断 Oracle 余量或接触信号保真度。','execution.md#Q1–Q4','major')
nxt=['原宿主按 T0233 和原 remote_attempt 仅收果、核实实际计费与终态，保留已登记墙钟，禁止重新提交。','若有原始测量，由原流程核验摘要、执行身份和分母后交独立验收。本单不启动 Stage-0b。']
obj=dict(id=P['request_key'],verdict='BLOCKED',summary=summary,findings=findings,next=nxt,artifacts=[x['path'] for x in refs],gpuh=None,
    general=dict(role='execution',packet_sha256=P['packet'],token=s['token'],outcome='infrastructure',artifacts=refs,cpu_seconds=None,findings=[x['claim']+' '+x['evidence'] for x in findings]))
md='# NV501-14 · Stage-0a · BLOCKED\n\n'+summary+'\n\n'+Path('execution.md').read_text(encoding='utf8').split('\n',1)[1]+'\n## 原键对账\n\n'+'\n\n'.join(x['claim']+' 见 '+x['evidence'] for x in findings[:2])+'\n\n远端作业为 '+r['remote']['job']+'，远端尝试为 '+r['remote']['attempt']+'。费用未决，gpuh 和 cpu_seconds 均为 null。\n\n'+'\n'.join('- '+x for x in nxt)+'\n'
for name,content in [('reply.md',md),('reply.json',json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2))]:
    p=a/name
    assert not p.exists()
    tmp=p.with_suffix('.'+name.split('.')[-1]+'.tmp')
    tmp.write_bytes(content.encode('utf8'))
    os.replace(tmp,p)
    assert not p.read_bytes().startswith(b'\xef\xbb\xbf')
    print(name,p.stat().st_size,sha(p))
assert json.loads((a/'reply.json').read_text(encoding='utf8'))==obj
print('verified',len(refs))

