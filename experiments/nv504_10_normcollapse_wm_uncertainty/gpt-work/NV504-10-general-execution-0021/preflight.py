import sys, time
start=time.monotonic()
from assets import ROOT, TASKS, COMMIT, write, sha, valid, json, Path
sys.path.insert(0,str(ROOT/'deps'))
import gymnasium as gym
import h5py, numpy as np, mujoco, platform, inspect, hashlib
from importlib.metadata import version
import tier1_harness as th
M={'topic': 'NV504-10', 'name': 'IsoGauge-WM', 'created_at': '2026-12-24', 'protocol': 'Strict trajectory-level train/val_calib split and disjoint closed-loop evaluation seeds (G5 zero-leakage guarantee)', 'dataset_split': {'train_ratio': 0.85, 'val_calib_ratio': 0.15, 'split_seed': 42, 'granularity': 'episode_trajectory'}, 'probe_model_seeds': [1, 2], 'holdout_model_seeds': [11, 12, 13, 14, 15], 'probe_eval_episodes': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], 'holdout_eval_episodes': [10000, 10001, 10002, 10003, 10004, 10005, 10006, 10007, 10008, 10009, 10010, 10011, 10012, 10013, 10014, 10015, 10016, 10017, 10018, 10019, 10020, 10021, 10022, 10023, 10024, 10025, 10026, 10027, 10028, 10029, 10030, 10031, 10032, 10033, 10034, 10035, 10036, 10037, 10038, 10039, 10040, 10041, 10042, 10043, 10044, 10045, 10046, 10047, 10048, 10049], 'version': 'v2_disjoint_holdout_10000_10049', 'amended_at': '2026-12-24', 'amendment_reason': 'Minari Hopper-v5 (seeds 123..1449) and Walker2d-v5 (seeds 123..1166) overlapped with legacy holdout [100..149] on 123..149; reassigned formal holdout_eval_episodes to strictly disjoint [10000..10049] (0 overlap with all dataset collection seeds and probe [0..19]).'}
MAPS={'hopper': '8e8eef32e53e04d5887e0a69564bca795fac2acab1de2861be94bd694611181c', 'walker2d': '0e35a05ea459b4eef5bbe706bf8080ecaafc9adea43a7c3354ec3984cb58262b'}
DATA=ROOT
DIGEST="abe36b9fcc32dda0f9784fa76f315defe337c7502f363b056c35a36d5a6640e5"
ARMS=['Post','Raw','CLR_or_unit','Cumulative','PETS','PETS+CLR','MOBILE','IsoGauge-Prop','State-MOPO-H5']
def check(x,desc):
    if not x:raise ValueError(desc)
def intersection(ids,seed,excluded):
    return sorted(set(seed[int(i)] for i in ids)&set(excluded))
def one(t,m):
    ident,size,digest,blob=TASKS[t]
    meta_path=DATA/(t+'_metadata.json')
    file=DATA/(t+'_main_data.hdf5')
    check(valid(meta_path,t) and valid(file,t),'upstream integrity')
    meta=json.loads(meta_path.read_text('utf8'))
    spec=json.loads(meta['env_spec'])
    check(meta['dataset_id']==f'mujoco/{t}/medium-v0' and spec['id']==ident and
          spec['kwargs']=={} and spec['max_episode_steps']==1000,'unexpected environment')
    env=gym.make(ident,**spec['kwargs'])
    try:
        u=env.unwrapped
        check(u.frame_skip==4 and u.dt==.008 and env.spec.max_episode_steps==1000,'clock')
        check(np.all(env.action_space.low==-1) and np.all(env.action_space.high==1),'action range')
        config={'obs_dim':env.observation_space.shape[0],'action_dim':env.action_space.shape[0],
                'action_limit':1.,'max_steps':env.spec.max_episode_steps,'control_hz':1/u.dt}
        for k in ('observation','action'):
            check(json.loads(meta[k+'_space'])['shape']==[config[k[:3]+'_dim' if k=='observation' else 'action_dim']],'shape')
        arm_check=th.assert_arm_parity({a:config.copy() for a in ARMS})
        with h5py.File(file,'r') as f:
            n=len(f)
            check(n==meta['total_episodes'],'episode count')
            seed=[];length=[]
            for i in range(n):
                g=f[f'episode_{i}']
                check(int(g.attrs['id'])==i,'source id')
                seed.append(int(g.attrs['seed']))
                length.append(int(g.attrs['total_steps']))
            check(sum(length)==meta['total_steps'],'step count')
            cfg=m['dataset_split']
            ids=np.random.default_rng(cfg['split_seed']).permutation(n)
            train,val=np.split(ids,[int(n*cfg['train_ratio'])])
            check(set(train).isdisjoint(val) and sorted(ids)==list(range(n)),'split')
            hold=m['holdout_eval_episodes'];probe=m['probe_eval_episodes']
            excluded=set(hold+probe)
            overlap={k:intersection(s,seed,hold) for k,s in
                     [('all',ids),('train',train),('val_calib',val)]}
            probes=intersection(ids,seed,probe)
            train_set=set(train)
            rows=[[i,seed[i],length[i],'train' if i in train_set else 'val_calib',
                   seed[i] in hold,seed[i] in probe] for i in range(n)]
            check(hashlib.sha256(json.dumps([r[:4] for r in rows]).encode()).hexdigest()==MAPS[t],'map drift')
            check(not overlap['all'] and not probes,'seed intersection')
            path=ROOT/(t+'_episode_map.json')
            write(path,dict(dataset=meta['dataset_id'],columns=['episode_id','collection_seed','steps',
                 'candidate_split','sealed_seed_hit','probe_seed_hit'],rows=rows))
            # No scoring or learning. Fixed, reset-only identity controls and one ID step.
            clean=[i for i,s in enumerate(seed) if s not in excluded]
            sample=[clean[j] for j in np.linspace(0,len(clean)-1,8,dtype=int)]
            obs=[];ref=[];checks=[]
            for i in sample:
                s=seed[i]
                check(s not in excluded,'eval seed forbidden even for smoke')
                g=f[f'episode_{i}']
                ob,_=env.reset(seed=s)
                a=g['actions'][0]
                check(env.action_space.contains(a),'action outside box')
                delta=rd=0.
                flags=True
                for h in range(min(15,length[i])):
                    y,r,done,trunc,_=env.step(g['actions'][h])
                    if h==0:first_ob=float(abs(g['observations'][1]-y).max());first_r=float(abs(g['rewards'][0]-r))
                    delta=max(delta,float(abs(g['observations'][h+1]-y).max()))
                    rd=max(rd,float(abs(g['rewards'][h]-r)))
                    flags &= bool(done==g['terminations'][h] and trunc==g['truncations'][h])
                    if done or trunc:break
                x=g['observations'][0]
                ref.append(x);obs.append(ob)
                checks.append(dict(episode=i,seed=s,reset_maxabs=float(abs(x-ob).max()),
                    one_step_obs=first_ob,one_step_reward=first_r,next_maxabs=delta,steps_checked=h+1,
                    reward_abs=rd,
                    same_flags=flags))
            t0=th.assert_zero_t0_leakage({'file':ref,'reset':obs},atol=1e-6)
            wrong=np.max(np.abs(np.asarray(ref)-np.roll(obs,1,axis=0)),axis=1)
            return dict(dataset=meta['dataset_id'],minari_version=meta['minari_version'],requires=meta['requirements'],
                upstream_commit=COMMIT,hdf5_sha256=digest,hdf5_size=size,metadata_blob=blob,
                metadata_sha256=sha(meta_path),spec=spec,frame_skip=u.frame_skip,dt=u.dt,config=config,
                reset_source_sha256=hashlib.sha256(inspect.getsource(u.reset_model).encode()).hexdigest(),
                observation='qpos[1:] + clipped qvel',reset_noise=float(u._reset_noise_scale),
                declared_arms_only=arm_check,episodes=n,steps=sum(length),seeds=[min(seed),max(seed)],
                unique=len(set(seed)),all_seeds_equal_123_plus_id=all(s==123+i for i,s in enumerate(seed)),
                split_sizes=[len(train),len(val)],split_disjoint=True,holdout_hits=overlap,probe_hits=probes,
                holdout_conflicting_ids=[i for i,s in enumerate(seed) if s in hold],
                map_sha256=sha(path),smoke=checks,smoke_t0=t0,
                rotated_seed_negative_control_min_maxabs=float(wrong.min()),
                smoke_pass=bool(min(wrong)>1e-6 and all(
                    x['next_maxabs']<=1e-6 and x['reward_abs']<=1e-6 and x['same_flags'] for x in checks)))
    finally:env.close()
def main():
    m=M
    check(set(m['probe_model_seeds']).isdisjoint(m['holdout_model_seeds']) and
          set(m['probe_eval_episodes']).isdisjoint(m['holdout_eval_episodes']),'manifest collision')
    check(tuple(map(int,mujoco.__version__.split('.')[:2]))>=(3,2) and int(gym.__version__.split('.')[0])>=1,'runtime version')
    results={t:one(t,m) for t in TASKS}
    blocked=any(r['holdout_hits']['all'] or r['probe_hits'] or not r['smoke_pass'] for r in results.values())
    out=dict(manifest_sha256=DIGEST,python=platform.python_version(),
        packages={k:version(k) for k in ['numpy','gymnasium','mujoco','h5py','glfw','PyOpenGL']},
        scope='preflight only; declared arm spec is not a runtime arm check',
        split='candidate only: numeric episode order, default_rng(42) per task, first floor(0.85 N) train',
        invariant='all episodes must belong to train or val_calib; every collection seed intersection persists under any such partition',
        held_out_resets=0,probe_eval_resets=0,training=False,results=results,
        status='BLOCKED' if blocked else 'METADATA_CHECK_ONLY',wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time())
    write(ROOT/'preflight.json',out)
    print(out['status'],out['cpu_seconds'])
    for t,r in results.items():
        print(t,r['split_sizes'],{k:len(v) for k,v in r['holdout_hits'].items()},r['smoke_pass'],
              max(c['reset_maxabs'] for c in r['smoke']),max(c['next_maxabs'] for c in r['smoke']))
    return 23 if blocked else 0
if __name__=='__main__':
    DATA=Path(sys.argv[1])
    sys.exit(main())
