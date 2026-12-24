"""Verify the original queue JSON before reading embedded paired records."""
import time,base64,io,sys,hashlib
from assets import ROOT as W,write,sha,json,Path
import numpy as np
from collections import defaultdict
task=next(t for t in json.loads((Path(sys.argv[1])/'gpu_tasks.json').read_bytes())['tasks'] if t['id']==sys.argv[2])
assert task['argv_task']=='NV504-10-general-execution-0021-ff4d841b58'
if not (W/'queue_receipt.json').exists():write(W/'queue_receipt.json',{k:v for k,v in task.items() if k in ('id','status','rc','node','argv_task','result_sha256','attempt_records','created_at','started_at','finished_at','actual_gpuh','wall_seconds')})
source=W/'harvest.json'
try:signature=sha(source)
except PermissionError:
    source=W/'verified_receipt.json'
    signature=sha(source)
assert task['rc']==0 and task['status']=='done' and signature==task['result_sha256']
raw=json.loads(source.read_bytes())
assert raw['request']==task['argv_task']
assert raw['attempt']=='a1_87de6a22' and raw['packet']==json.loads((W/'binding.json').read_bytes())['packet']
def decode(key):
    return np.load(io.BytesIO(base64.b64decode(raw['arrays'][key])),allow_pickle=False)
def stats(x):
    y=np.asarray(x)
    return dict(n=len(y),mean=float(y.mean()),min=float(y.min()),max=float(y.max()))
summary=dict(status=raw['status'],source=task['result_sha256'],checks={},rows=[],by_task={},equal_task={},closed={})
keys=defaultdict(list)
for g,model in raw['summary'].items():
    t,seed,norm=g.split('/')
    actions=decode(f'{t}/{seed}/actions')
    ids=actions['id'];valid=actions['log'][...,0].astype(bool)
    m=json.loads((W/(t+'_episode_map.json')).read_bytes())
    assert ids.tolist()==[r[:3] for r in m['rows'] if r[3]=='val_calib']
    assert np.max(abs(actions['actions']))<=1
    assert np.array_equal(actions['fold'],np.random.default_rng(42).permutation(len(ids))%3)
    if norm=='state':continue
    for mode,data in model.items():
        if g+'/'+mode not in raw['arrays']:continue
        arr=decode(g+'/'+mode)
        assert np.allclose(arr['raw'],arr['shift']+arr['centered'],atol=1e-4,rtol=1e-4)
        name=g+'/'+mode
        summary['checks'][name]=dict(translation_max=float(arr['translation'][valid].max()),
            jv_fd_abs=stats(abs(arr['jv']-arr['fd'])[valid]),equivalence=stats(arr['equiv'][valid]),
            id_shift_share=stats((arr['shift'][:,0]/np.maximum(arr['raw'][:,0],1e-12))[valid[:,0]]))
        for k,shift in enumerate(['id','small','large','random']):
            x=data[shift];mask=valid[:,k]
            assert mask.sum(0).tolist()==x['n']
            if x['fixed']<5:continue
            fixed=mask.all(1)
            assert np.allclose(arr['post'][fixed,k].mean(0),x['fixed_post'])
            y=x['fixed_post'];e=x['fixed_err'];h=x['peak']-1
            row=dict(name=name,shift=shift,n=x['n'],fixed=x['fixed'],peak=h+1,clear=x['clear'],left=x['left'],right=x['right'],
                     growth=x['growth'],post=[y[0],y[h],y[-1]],err=[e[0],e[-1]],reverse=x['reverse_steps'],
                     jv=[x['fixed_jv'][h],x['fixed_jv'][-1]],gf=[x['fixed_gf'][h],x['fixed_gf'][-1]],
                     realized_displacement=stats(actions['log'][:,k,:,3][mask]),clip=stats(actions['log'][:,k,:,4][mask]),
                     standardized_distance=stats(actions['log'][:,k,:,5][mask]))
            if k:
                for H in ['10','15']:
                    v=x[H]
                    row[H]=v
                    if 'gf-post' not in v:continue
                    for label,metric in [('gf-post','rho'),('gf-post','ood'),('gf-raw','ood')]:
                        point=v[label][metric][0]
                        if point is not None:keys[t,norm,mode,shift,H,label,metric].append(point)
            summary['rows'].append(row)
by=defaultdict(list)
for (t,*rest),values in keys.items():
    label='/'.join(rest)
    summary['by_task'][t+'/'+label]=stats(values)
    if len(values)==2:by[label].append(np.mean(values))
for label,v in by.items():
    if len(v)==2:summary['equal_task'][label]=float(np.mean(v))
paired=defaultdict(list)
for name,res in raw.get('returns',{}).items():
    task0,seed,norm,H=name.split('/')
    rows=raw['closed'][name]
    for arm,r in rows.items():
        assert len(r['R'])==20 and np.allclose(r['t0'],rows['post']['t0'],atol=1e-6)
        if arm=='iso':continue
        d=res['iso']['pairs'][arm]
        paired[norm,H,arm].append((task0,seed,d))
for key,rs in paired.items():
    if len(rs)!=4:continue
    pct=[r['pct'][0] for _,_,r in rs if r['pct'] is not None]
    summary['closed']['/'.join(key)]=dict(raw=stats([r['raw'][0] for _,_,r in rs]),pct=stats(pct) if len(pct)==4 else None,
       worst=min(rs,key=lambda x:x[2]['raw'][0]))
summary['cpu_seconds']=time.process_time()
write(W/'paired_summary.json',summary)
print(raw['status'],raw.get('error',''),raw.get('gate',{}).get('flags'),raw.get('device'),raw['wall_seconds'],raw['cpu_seconds'])
print('slices',len(summary['rows']))
for k,v in summary['equal_task'].items():
    if '/large/' in k:print(k,round(v,5))
