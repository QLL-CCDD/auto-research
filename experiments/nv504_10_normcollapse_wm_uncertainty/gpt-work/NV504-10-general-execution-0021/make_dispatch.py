from pathlib import Path
import sys
W=Path(__file__).resolve().parent
P=W.with_name(W.name[:-4]+'0016')
s=(P/'dispatch.py').read_text('utf8')
for a,b in [('0016-c26695193f','0021-ff4d841b58'),('a1_76d096bb','a1_87de6a22'),('6000','5550'),('6200','5990'),('1.77','1.600'),("'auto'","'colab-g1'"),('mujoco,gymnasium','torch,gymnasium'),('5910','5460'),('5800','5350'),('1798300799','1798185600'),('6595','6349'),('queue_margin=372','queue_margin=180'),('local_cpu_reserve=395','local_cpu_reserve=359'),('time.time()+5550','time.time()+5760'),("    write(ROOT/'upload_spec.json',explicit)","    write(ROOT/'dry_args.json',args)\n    write(ROOT/'upload_spec.json',explicit)")]:
    assert a in s,a
    s=s.replace(a,b)
s=s[:s.index("    r=call(")]+"""    regression=read(ROOT/'transfer_regression.json')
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
"""+s[s.index('    second=call'):]
s=s.replace('for z in (x,y):',"""assert y['node']=='colab-g1' and 'start_new_session' in y['remote_cmd'] and 'killpg' in y['remote_cmd']
    for z in (y,):""").replace("    costs['dry']","    costs['transfer_children']=regression['children_cpu']\n    costs['dry']").replace("dict(dry=x,g1=y","dict(history=history,capability=cap,isolated_dependencies='mujoco>=3.2,<4 checked inside entry before replay',g1=y")
s=s.replace("    assert previous['argv']", """    assert sum(previous['local_costs'].values())+5990+100<=6349
    assert previous['argv']""")
with (W/'dispatch.py').open('x',encoding='utf8',newline='') as f:f.write(s)