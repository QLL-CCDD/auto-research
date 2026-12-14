import sys, json, numpy as np
from scipy import stats
D=sys.argv[1]; sys.path.insert(0,D)
import run_position_gateP1_unified_audit as P1
d=json.load(open(D+'/data_public/public_proxy_panels.json',encoding='utf-8'))
se=d['simplerenv_2405_05941']['tasks']
cw=d['ctrlworld_2510_10125']['rows']
wg=d['worldgym_2506_00613']['tasks']
cfgs={
 'SimplerEnv PickCoke Full6 n=75': (np.array(se[0]['real']),75),
 'SimplerEnv OpenDrawer Full6 n=27': (np.array(se[2]['real']),27),
 'Ctrl-World pooled21 n=20': (np.array([r['sr_real'] for r in cw]),20),
 'WorldGym pooled51 n=10': (np.array([v for t in wg for v in t['real']]),10),
}
rng=np.random.default_rng(1)
REPS=300
for name,(r0,n) in cfgs.items():
    ptrue,_,_=P1.empirical_bayes_shrink(r0,np.full(len(r0),n))   # use Louis p as truth
    row=[]
    for mult in [None,10,3,1]:
        fails=0;valid=0
        for b in range(REPS):
            real=rng.binomial(n,ptrue)/n
            prox=ptrue.copy() if mult is None else rng.binomial(n*mult,ptrue)/(n*mult)
            if np.std(real)==0 or np.std(prox)==0: continue
            tau=float(stats.kendalltau(prox,real).statistic)
            if np.isnan(tau): continue
            rl,_,_=P1.empirical_bayes_shrink(real,np.full(len(real),n))
            res=P1.simulate_oracle_null(rl,np.full(len(real),n),tau,n_mc=1000,seed=b)
            valid+=1; fails+=res['verdict']=='GENUINE_PROXY_FAILURE'
        row.append(f"N_u={'inf' if mult is None else str(mult)+'n'}: {100*fails/max(valid,1):.1f}%")
    print(name,' | '.join(row))
