import hashlib, time, os, pathlib, json, sys, urllib.request, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
COMMIT='8e62dc7f7fcb4a19f8f869c65402d4bb60049117'
TASKS={
'hopper':('Hopper-v5',139555224,'17c1b07d01ce461bb9b2866ad0356c542678b66b886b5ed6c066733a75c52c84','cdbf1c71375631a8dda5b70f603d3270fcf92d93'),
'walker2d':('Walker2d-v5',210762366,'f90c7cf09bb410713422b6e8a4bb554ffc295940491d0ecb8d1974cea2c68e10','15f6c98de6f51364d7dca02a503b75dcc0db5652')}
def write(p,x):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
    os.replace(tmp,p)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
META={'hopper':'28a2dc4dfa9d152be726b7726eec5c817fa3be984f1b60393cad215625a600b6',
      'walker2d':'41e1b9a5560eaffdc414a97c2ccf004535e50a10dd1855bbb386980e10cd686b'}
def valid(p,t):
    if not p.is_file():return False
    if 'metadata' in p.name:
        b=p.read_bytes()
        return sha(p)==META[t] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==TASKS[t][3]
    return p.stat().st_size==TASKS[t][1] and sha(p)==TASKS[t][2]
def fetch(log):
    for name in ('metadata.json','main_data.hdf5'):
        for t in TASKS:
            p=ROOT/(t+'_'+name)
            if valid(p,t):continue
            tmp=Path(str(p)+'.download')
            for trial in range(3):
                if time.time()+5155+110+32>=float(os.environ.get('NV_DEADLINE','inf')):
                    raise TimeoutError('preserve remaining comparison budget')
                domain='huggingface.co'
                url=f'https://{domain}/datasets/farama-minari/mujoco/resolve/{COMMIT}/{t}/medium-v0/data/{name}'
                start=time.monotonic()
                n=0
                try:
                    if valid(tmp,t):
                        os.replace(tmp,p)
                        log.append(dict(url=url,status='verified partial',seconds=time.monotonic()-start))
                        break
                    n=tmp.stat().st_size if tmp.exists() else 0
                    if n and (name=='metadata.json' or n>=TASKS[t][1]):
                        tmp.rename(Path(str(tmp)+'.bad'+str(time.time_ns())))
                        n=0
                    if time.time()+5155+110+32>=float(os.environ.get('NV_DEADLINE','inf')):
                        raise TimeoutError('preserve remaining comparison budget')
                    req=urllib.request.Request(url,headers={'Range':f'bytes={n}-'} if n else {})
                    with urllib.request.urlopen(req,timeout=30) as resp:
                        if resp.status==206: assert resp.headers['Content-Range'].startswith(f'bytes {n}-')
                        with open(tmp,'ab' if resp.status==206 else 'wb') as f:
                            while True:
                                b=resp.read(1<<20)
                                if not b:break
                                f.write(b)
                                if time.monotonic()-start>240 or time.time()+5155+110+32>=float(os.environ.get('NV_DEADLINE','inf')):raise TimeoutError('transfer')
                    if name=='main_data.hdf5' and tmp.stat().st_size<TASKS[t][1]:
                        raise IOError('short read')
                    if not valid(tmp,t):
                        tmp.rename(Path(str(tmp)+'.bad'+str(time.time_ns())))
                        raise ValueError('integrity')
                    os.replace(tmp,p)
                    msg='verified'
                except Exception as e:
                    msg=type(e).__name__+' '+str(e).split('?')[0][:180]
                partial=tmp.stat().st_size if tmp.exists() else 0
                log.append(dict(url=url,status=msg,partial_bytes=partial,seconds=time.monotonic()-start))
                print(log[-1],flush=True)
                if msg=='verified':break
            if not valid(p,t):raise RuntimeError(f'no verified {t}/{name}, abort before any dependent download')
    assert all(valid(ROOT/(t+'_'+f),t) for t in TASKS for f in ('metadata.json','main_data.hdf5'))
if __name__=='__main__':
    log=[]
    try:fetch(log)
    finally:write(ROOT/('fetch_'+str(time.time_ns())+'.json'),dict(events=log,cpu=time.process_time()))
