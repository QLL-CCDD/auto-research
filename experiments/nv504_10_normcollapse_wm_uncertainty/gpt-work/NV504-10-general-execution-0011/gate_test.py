import time
from diagnose import *
from assets import write
x=np.arange(15,dtype=float)
def make(err,post,rho,auc0,poll=.08):
    v=peaks(np.tile(post,(12,1)),np.tile(err,(12,1)),draws(12))
    for h in ('10','15'):
        v[h]={'gf-post':{'rho':[rho]*3,'ood':[auc0]*3},'gf-raw':{'ood':[poll]*3}}
    return v
def run(a,b):
    data={'task/1/'+kind:{mode:dict(small=v,large=v) for mode,v in [('mopo',a),('pets',b)]} for kind in ('sim','ln')}
    return gates(data)
peak=50-(x-7)**2
a=make(x,peak,0,0)
b=make(x,x,0,0)
c=make(x,x,.12,.06)
d=make(np.where(x==4,1,x),peak,.2,.1)
assert a['peak']==8 and a['clear'] and not b['clear'] and d['reverse_steps']==[5]
assert run(b,b)['flags']['double_veto']
assert not run(b,a)['stop'] and run(b,a)['propagation_forks']
assert all(z['pass_point'] for z in run(c,c)['rows'])
assert not any(z['pass_point'] for z in run(d,d)['rows'])
assert not run(make(x,x,.10,.05),b)['flags']['double_veto']
assert run(make(x,peak,.12,.06,.04),make(x,peak,.12,.06,.04))['flags']['pollution_excluded']
assert run(dict(a,**{'10':{}}),a)['stop']
write(ROOT/'gate_test.json',dict(passed=True,interior=a,reversal=d,paired=run(b,a),cpu_seconds=time.process_time()))