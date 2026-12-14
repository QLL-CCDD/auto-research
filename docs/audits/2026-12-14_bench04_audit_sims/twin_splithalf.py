import sys, json, numpy as np
from scipy import stats
D=sys.argv[1]
sys.path.insert(0,D)
import run_position_gateP2_confounder_free_ppi as P2
d=json.load(open(D+'/results/position_gateP2_confounder_free_ppi.json',encoding='utf-8'))
rng=np.random.default_rng(0)
print("== Split-half TWIN positive control (proxy = same target env, independent episodes) ==")
for task in ['square','can','lift']:
    t=d['tasks'][task]
    R=np.array([t['raw_binary_trials_real'][p] for p in t['policy_names']],float)  # 24x128
    for half in [64]:
        fails=0; reps=200; taus=[]
        for r in range(reps):
            perm=rng.permutation(R.shape[1]); A=perm[:half]; B=perm[half:2*half]
            prox=R[:,A].mean(1); real=R[:,B].mean(1)
            tau=float(stats.kendalltau(prox,real).statistic); taus.append(tau)
            res=P2.oracle_null_deattenuation(real,tau,n_trials=half,n_mc=2000,seed=1000+r,prior='louis_eb')
            fails+= res['verdict']=='GENUINE_PROXY_FAILURE'
        print(f"{task}: twin-proxy n={half}: mean tau={np.mean(taus):.3f}, false 'GENUINE_PROXY_FAILURE' rate = {100*fails/reps:.1f}% (nominal 2.5%)")
    # also n=10 matched subsample twin
    for nsub in [10,20]:
        fails=0; reps=200
        for r in range(reps):
            perm=rng.permutation(R.shape[1]); A=perm[:nsub]; B=perm[nsub:2*nsub]
            prox=R[:,A].mean(1); real=R[:,B].mean(1)
            if np.std(prox)==0 or np.std(real)==0: continue
            tau=float(stats.kendalltau(prox,real).statistic)
            res=P2.oracle_null_deattenuation(real,tau,n_trials=nsub,n_mc=1000,seed=5000+r,prior='louis_eb')
            fails+= res['verdict']=='GENUINE_PROXY_FAILURE'
        print(f"   twin n_proxy=n_real={nsub}: false-failure rate {100*fails/reps:.1f}%")
