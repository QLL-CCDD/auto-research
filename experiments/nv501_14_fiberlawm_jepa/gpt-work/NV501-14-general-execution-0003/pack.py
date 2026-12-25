from base import *
import zipfile,io
t=time.process_time()
D=read('data.json')
v=dict(np.load(Path(sys.argv[1])/P['valfile']))
e=env_new()
e.reset(seed=P['seed'])
cube=set(e._cube_geom_ids_list[0])
def contact(i):
    e.set_state(v['qpos'][i],v['qvel'][i])
    for a,b in e._data.contact.geom:
        if b in cube:a,b=b,a
        if a in cube and b not in cube and e._model.body_weldid[e._model.geom_bodyid[b]]!=0:return True
    return False
# One uniformly located contiguous block per independent trajectory, 100 valid transitions.
ep=np.array(D['fit']+D['test'])
rng=np.random.default_rng(P['seed'])
j=ep[:,None]*1001+rng.integers(0,899,(68,1))+np.arange(103)
ix=j[:,2:-1]
con=np.array([[contact(i) for i in r[2:]] for r in j])
e.close()
sel=[r['index'] for r in D['rows']]
targets=[r['index']+r['offset'] for r in D['rows']]
picked=sel+targets
arrays=dict(positions=v['qpos'][picked],velocity=v['qvel'][picked],frames=v['observations'][picked],
            ep=ep,index=ix,pixels=v['observations'][j],a=v['actions'][ix],da=v['actions'][ix]-v['actions'][ix-1],
            dp=v['qpos'][ix+1,-7:-4]-v['qpos'][ix,-7:-4],contact=con[:,1:]|con[:,:-1])
assert np.all(ix//1001==ep[:,None]) and np.min(ix%1001)>=2 and np.max(ix%1001)<1000
with zipfile.ZipFile('evaluation.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for k,vv in arrays.items():
        f=io.BytesIO();np.save(f,vv,allow_pickle=False)
        z.writestr(k+'.npy',f.getvalue())
r=dict(sha=sha('evaluation.zip'),bytes=Path('evaluation.zip').stat().st_size,contact=arrays['contact'].sum(1).tolist(),cpu=time.process_time()-t)
save('packed.json',r);print(r)

