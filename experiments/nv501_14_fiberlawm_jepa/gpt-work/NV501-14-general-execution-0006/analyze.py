"""Postprocess the single terminal result. Unit of resampling = one source trajectory."""
from base import *
import math,base64,io
def interval(v):
    v=np.asarray(v)
    rng=np.random.default_rng(P['seed'])
    return np.percentile(v[rng.integers(len(v),size=(P['bootstrap'],len(v)))].mean(1),[2.5,97.5]).tolist()
def wilson(n,k):
    z=1.95996398454
    p=k/n
    w=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [(p+z*z/(2*n)+a*w)/(1+z*z/n) for a in (-1,1)]
def table(m):
    out={}
    D=read('data.json')
    assert len(set(r['episode'] for r in D['rows']))==32
    for solver in P['planners']:
        res=out[solver]={}
        for arm in P['arms']:
            if arm not in m['runs']:continue
            run=m['runs'][arm]
            assert run['step']==P['steps'] and run['result']['seed']==P['seed']
            rows=[r for r in m['trials'][arm] if r['planner']==solver]
            assert len(rows)==32
            for i,(r,target) in enumerate(zip(rows,D['rows'])):
                assert all(r[k]==v for k,v in target.items())
                assert r['t0']==m['reset'][i]['t0'] and r['d0']>.04 and r['arm']==arm
                assert len(r['actions'])==len(r['distances'])==r['steps']<=P['max_steps']
                assert np.isfinite(r['distances']).all() and np.abs(r['actions']).max()<=1
                assert r['success']==(min(r['distances'])<=.04)==(r['reason']=='success')
            x=np.array([r['success'] for r in rows])
            k=int(x.sum())
            assert k==run['result']['counts'][solver]
            sub={}
            for key,fn in [('d0_le_10cm',lambda r:r['d0']<=.1),('d0_gt_10cm',lambda r:r['d0']>.1),
                           ('offset25_32',lambda r:r['offset']<=32),('offset33_40',lambda r:r['offset']>32)]:
                vals=[r['success'] for r in rows if fn(r)]
                sub[key]=[sum(vals),len(vals)]
            y=res[arm]=dict(n=32,k=k,sr=k/32,wilson95=wilson(32,k),slices=sub,failures=[r['seed'] for r in rows if not r['success']],
                timeouts=sum(r['reason']=='horizon' for r in rows),plan_ms=float(1000*np.mean([np.mean(r['plan_s']) for r in rows])),
                first_failure=next((dict(seed=r['seed'],d0=r['d0'],closest=min(r['distances']),final=r['distances'][-1]) for r in rows if not r['success']),None))
            if arm=='Oracle':oracle=x
            else:
                delta=oracle-x
                y.update(oracle_minus_pp=float(delta.mean()*100),paired95_pp=interval(delta*100),
                    oracle_only=int((delta>0).sum()),arm_only=int((delta<0).sum()),above15=bool(delta.sum()>=5),above20=bool(delta.sum()>=7))
    return out
def score(y,pred,mask):
    # Sufficient statistics are per trajectory, conditional on the frozen OLS fit.
    y=y.astype('float64');pred=pred.astype('float64')
    n=mask.sum(1)
    v=np.stack([((y-pred)**2*mask[...,None]).sum(1),(y*mask[...,None]).sum(1),(y**2*mask[...,None]).sum(1)],1)
    g=np.random.default_rng(P['seed'])
    weights=g.multinomial(len(y),[1/len(y)]*len(y),size=P['bootstrap'])
    weights=np.vstack([np.ones(len(y)),weights])
    err,s,ss=np.moveaxis((weights@v.reshape(len(y),-1)).reshape(len(weights),3,-1),1,0)
    denom=ss-s*s/np.maximum(1,weights@n)[:,None]
    scores=1-np.divide(err,denom,out=np.full_like(err,np.nan),where=denom>1e-12)
    def summary(a):
        finite=a[1:][np.isfinite(a[1:])]
        return dict(r2=float(a[0]) if np.isfinite(a[0]) else None,ci95=np.percentile(finite,[2.5,97.5]).tolist() if len(finite) else None,draws=len(finite))
    return dict(n=int(n.sum()),episodes=int((n>0).sum()),dims=[summary(a) for a in scores.T],macro=summary(scores.mean(1)))
def probes(m):
    d=dict(np.load('evaluation.zip'))
    out={}
    for arm,row in m['pred'].items():
        pack=base64.b64decode(row['npz'])
        z=dict(np.load(io.BytesIO(pack)))
        (root/(arm+'_pred.npz')).write_bytes(pack)
        contact=d['contact'][34:]
        out[arm]={}
        for key,val in [('s_u',z['truth_u']),('u_a',d['a'][34:]),('u_da',d['da'][34:]),('u_dp',d['dp'][34:])]:
            out[arm][key]={k:score(val,z[key],mask) for k,mask in [('all',np.ones_like(contact)),('contact',contact),('free',~contact)]}
    return out
def collect(qdir):
    t=time.process_time()
    jobs=json.loads((qdir/'gpu_tasks.json').read_text(encoding='utf-8-sig'))['tasks']
    q,=[j for j in jobs if j['argv_task']==P['request_key']] if all('argv_task' in j for j in jobs) else [j for j in jobs if j.get('argv_task')==P['request_key']]
    sub=json.loads((Path(sys.argv[2])/'gpu-submission.json').read_bytes())
    assert sub['id']==q['id'] and sub['request']==sub['task']==P['request_key']
    assert sub['attempt']==P['attempt_id'] and sub['topic']==P['topic']
    assert q['codex_general']=={k:sub[k] for k in ('attempt','topic','request','payload_sha256')}
    assert Path(sub['output']).as_posix()==(root.relative_to(root.parents[3])/'measurement.json').as_posix()
    save('submission.json',sub)
    assert q['status'] in ('failed','done','cancelled') and not q.get('reconcile_needed')
    q.pop('run_token',None)
    save('queue_receipt.json',q)
    records=q.get('attempt_records',[])
    wall=sum(r['wall_s'] for r in records) if records and all(isinstance(r.get('wall_s'),(float,int)) for r in records) else None
    m={}
    if q['status']=='done':
        assert q['result_sha256']==sha('measurement.json')
        m=read('measurement.json')
        assert m['attempt']==P['attempt_id'] and m['request']==P['request_key']
        if m.get('files'):
            for file,h in m['files'].items():assert sha(file)==h
        if m['status']=='completed':
            assert all(not v for v in m['device']['tf32']) and len(records)==1
            assert all(v['diff']==0 for v in m['reset']) and len(m['reset'])==32
            assert m['check']['replay']['cached']
            assert all(r['step']==4400 and r['result']['seed']==202614 for r in m['runs'].values())
            result=dict(stage=m['stage'],trials=table(m),diagnostics=probes(m),unmeasured=[k for k in P['order'] if k not in m['runs']])
            expected={'matrix_complete':7,'Oracle_below_half_both':1,'Direct1_within_10pp_both':3}[m['stage']]
            assert set(m['runs'])==set(P['order'][:expected])
            assert set(m['pred'])==set(m['runs'])-set(P['arms'])
            assert all(v['result']['reserved']<=16000*1024**2 for v in m['runs'].values())
            for arm in m['runs']:
                assert [r['step'] for r in m['curve'][arm]]==[1]+list(range(100,4401,100))
            for solver,group in result['trials'].items():
                for name,z in group.items():
                    z['worst_slice']=min((k for k,v in z['slices'].items() if v[1]),key=lambda k:z['slices'][k][0]/z['slices'][k][1])
                    z['plan_s_total']=sum(sum(r['plan_s']) for r in m['trials'][name] if r['planner']==solver)
            save('results_verified.json',result)
            print(json.dumps(result['trials'])[:2100])
        else:print(m['stage'],m.get('trace'),m.get('error'))
    local={name:read(name+'.json')['cpu'] for name in ('reuse','regression','gate')}
    local['analyze']=time.process_time()-t
    bill=dict(id=q['id'],status=q['status'],wall_s=wall,gpuh=wall/3600 if wall is not None else None,remote_cpu=m.get('cpu_s'),remote_wall=m.get('wall_s'),local=local,
        measured_cpu=sum(local.values())+m['cpu_s'] if 'cpu_s' in m else None,scope='queue attempt wall includes dispatch overhead; measured pipeline CPU excludes orchestration, CLI preflight, imports and receipt formatting')
    save('accounting.json',bill);print(bill)
if __name__=='__main__':
    os.chdir(root)
    collect(Path(sys.argv[1]))

