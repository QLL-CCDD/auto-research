import os,json,sys,time,hashlib
from pathlib import Path
import numpy as np
import tier1_harness as th
root=Path(__file__).resolve().parent
def read(f):return json.loads((root/f).read_text(encoding='utf8'))
def save(f,obj):
    p=root/f
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False),encoding='utf8')
    os.replace(tmp,p)
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
P=read('protocol.json')
S=read('fiberlawm_seed_partition.json')
def parity():
    return th.assert_arm_parity({k:dict(action_dim=5,obs_dim=12288,max_steps=P['max_steps'],action_limit=1.,control_hz=20) for k in P['arms']})
def env_new():
    import gymnasium as gym,ogbench
    e=gym.make('visual-cube-single-v0',mode='data_collection',terminate_at_goal=False).unwrapped
    assert e.action_space.shape==(5,) and abs(e.control_timestep()-.05)<1e-6
    return e
def reset(e,row,v):
    import mujoco
    e.reset(seed=row['seed'])
    i=row['index']
    q=v['qpos'][i]
    goal=v['qpos'][i+row['offset']]
    e.set_state(q.astype('float64'),v['qvel'][i].astype('float64'))
    mid=e._cube_target_mocap_ids[0]
    e._data.mocap_pos[mid]=goal[-7:-4]
    e._data.mocap_quat[mid]=goal[-4:]
    mujoco.mj_forward(e._model,e._data)
    assert np.array_equal(e._data.qpos,q) and not e._compute_successes()[0]
    return e.compute_observation().copy()
def check_reset(e,v,rows):
    out=[]
    for r in rows:
        frames={arm:reset(e,r,v) for arm in P['arms']}
        test=th.assert_zero_t0_leakage(frames,atol=1e-6)
        f=frames['Oracle']
        assert f.shape==(64,64,3)
        out.append(dict(t0=digest(f),seed=r['seed'],diff=test['max_abs_diff'],dataset_mae=float(np.abs(f.astype('f')-v['observations'][r['index']]).mean())))
    assert len(set(r['t0'] for r in out))==32
    return out
def bounds(d,n):
    assert np.array_equal(np.flatnonzero(d['terminals']),np.arange(1000,n*1001,1001))
    assert d['actions'].shape==(1001*n,5) and np.max(np.abs(d['actions']))<=1
    assert all(np.isfinite(d[k]).all() for k in ['actions','qpos','qvel'])
def prepare(cache):
    import zipfile
    t=time.process_time()
    assert S['probe_seeds']==list(range(14101,14133)) and len(set(S['holdout_seeds']))==60 and set(S['probe_seeds']).isdisjoint(S['holdout_seeds'])
    assert P['seed']==S['train_seeds'][0]
    p=np.random.default_rng(S['labeled_split_permutation_seed']).permutation(1000)
    ids={str(round(100*f)):p[:round(1000*f)].tolist() for f in S['labeled_fractions_nested']}
    ids['video']=p[50:].tolist()
    assert not set(ids['video'])&set(ids['5'])
    files={}
    for n,k in [(1000,'trainfile'),(100,'valfile')]:
        f=cache/P[k]
        with zipfile.ZipFile(f) as z:
            with z.open('observations.npy') as x:
                shape,_,dtype=np.lib.format.read_array_header_1_0(x) if np.lib.format.read_magic(x)==(1,0) else (None,None,None)
                assert shape==(n*1001,64,64,3) and dtype==np.uint8
            files[k]=dict(url=P['url']+f.name,size=f.stat().st_size,sha256=sha(f),crc={i.filename:i.CRC for i in z.infolist()},frames=n*1001,valid=n*1000)
        with np.load(f) as z:
            d={k:z[k] for k in z if k!='observations'}
            bounds(d,n)
            if n==1000:trainq=d['qpos']
            else:v=dict(d,observations=z['observations'])
    assert files['trainfile']['sha256']=='8de92b80f0c11d32b8621a98c473006313771a32da11a333b5d473db197d95c0'
    rows=[];used=set()
    for seed in S['probe_seeds']:
        rng=np.random.default_rng(seed)
        off=int(rng.integers(25,41))
        for ep in rng.permutation(100).tolist():
            if ep in used:continue
            q=v['qpos'][ep*1001:(ep+1)*1001,-7:-4].astype('float64')
            dist=np.linalg.norm(q[off:]-q[:-off],axis=1)
            ok=np.flatnonzero(dist>.04)
            if not len(ok):continue
            j=int(rng.choice(ok)); i=ep*1001+j;used.add(ep)
            rows.append(dict(seed=seed,episode=ep,start=j,goal=j+off,index=i,offset=off,d0=float(dist[j]),eligible=len(ok),
                state=digest(v['qpos'][i]),goal_pixels=digest(v['observations'][i+off])))
            break
    assert len(used)==len(set(x['state'] for x in rows))==32
    starts={v['qpos'][x['index']].tobytes() for x in rows}
    assert not any(q.tobytes() in starts for q in trainq)
    other=sorted(set(range(100))-used)
    out=dict(files=files,parity=parity(),numpy=np.__version__,seed_sha=sha('fiberlawm_seed_partition.json'),splits=ids,valid_steps={k:1000*len(a) for k,a in ids.items()},rows=rows,fit=other[:34],test=other[34:],holdout_overlap=0,train_start_overlap=0)
    save('data.json',out)
    e=env_new()
    try:
        checks=check_reset(e,v,rows)
        align=[]
        for r in rows:
            reset(e,r,v)
            i=r['index']
            e.step(v['actions'][i])
            align.append(float(np.max(abs(e._data.qpos-v['qpos'][i+1]))))
    finally:e.close()
    save('gate.json',dict(t0=checks,alignment_max_abs_qpos=align,cpu=time.process_time()-t))
    print(files, np.percentile(align,[0,50,100]),np.mean([x['dataset_mae'] for x in checks]))
if __name__=='__main__':prepare(Path(sys.argv[1]))
