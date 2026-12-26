from base import *
from fit import compatible,batch_pixels,torch
from evaluate import unpack
if os.name=='nt':
    from dm_control.utils import io
    reader=io.GetResource
    io.GetResource=lambda name,*a,**kw:reader(chr(92)*2+'?'+chr(92)+os.path.abspath(name),*a,**kw)
old=root.with_name(root.name.replace('0006','0003'))
t=time.process_time()
D=read('data.json')
src=read('reuse.json')
def orig(name):return json.loads((old/name).read_bytes())
assert all(sha(f)==v for f,v in src['manifest'].items() if f not in ('probe.py','fit.py','protocol.json'))
assert all(P[k]==v for k,v in orig('protocol.json').items() if k not in ('packet','request_key','attempt_id'))
assert S['probe_seeds']==list(range(14101,14133)) and len(set(S['holdout_seeds']))==60 and not set(S['holdout_seeds'])&set(S['probe_seeds'])
assert D['seed_sha']==sha('fiberlawm_seed_partition.json')
assert not D['holdout_overlap'] and not D['train_start_overlap']
for arm in ['Oracle','IDM1','IDM3','Direct1']:
    assert read('regression.json')[arm]['loss']==orig('regression.json')[arm]['loss']
p=np.random.default_rng(S['labeled_split_permutation_seed']).permutation(1000)
assert all(ids==(p[50:] if k=='video' else p[:10*int(k)]).tolist() for k,ids in D['splits'].items())
dev=[[1,24576,20000,True],[1,49152,42000,True],[1,24576,15999,False],[2,49152,42000,False],[1,15360,15360,False]]
for n,cap,free,ok in dev: assert compatible(n,cap<<20,free<<20)==ok
d,rows,v=unpack()
assert len(set(D['fit']+D['test']+[r['episode'] for r in rows]))==100
assert d['ep'].tolist()==D['fit']+D['test'] and np.all(d['index']//1001==d['ep'][:,None])
assert np.all(np.diff(d['index'])==1)
torch.set_num_threads(1)
px=torch.from_numpy(d['pixels'].reshape(-1,64,64,3))
a=torch.from_numpy(d['a'].reshape(-1,5))
records=[]
for step in [1,39,40,400,3900,4400]:
    ix=torch.arange((step-1)*256,step*256)%6800
    frame=ix[:,None]//100*103+ix[:,None]%100+torch.arange(4)
    y=batch_pixels(px,frame)
    assert y.dtype==torch.uint8 and torch.equal(px[frame],y)
    assert torch.equal(a[ix],torch.from_numpy(d['a'][ix.numpy()//100,ix.numpy()%100]))
    assert np.array_equal(d['index'].reshape(-1)[ix.numpy()],d['index'][ix.numpy()//100,0]+ix.numpy()%100)
    records.append(dict(step=step,frames=digest(y.numpy()),actions=digest(a[ix].numpy())))
e=env_new()
try: resets=check_reset(e,v,rows)
finally:e.close()
assert [r['t0'] for r in resets]==[r['t0'] for r in orig('gate.json')['t0']]
assert all(r['diff']==0 for r in resets)
report=dict(parity=parity(),t0=resets,alignment_source=src['other']['gate.json'],original_max_abs_qpos=max(orig('gate.json')['alignment_max_abs_qpos']),sampling=records,source='packed validation windows; real CUDA global step 1 checked per arm during training',devices=dev,valid=D['valid_steps'],cpu=time.process_time()-t)
save('gate.json',report); print(report['original_max_abs_qpos'],len(resets),report['cpu'])
