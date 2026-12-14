import sys, json, numpy as np
from scipy import stats
D=sys.argv[1]; sys.path.insert(0,D)
import run_position_gateP2_confounder_free_ppi as P2
d=json.load(open(D+'/results/position_gateP2_confounder_free_ppi.json',encoding='utf-8'))
rng=np.random.default_rng(7)
print("Twin control matched to Det@n design: proxy = mean of the OTHER 128-n target episodes, real = n-trial subsample")
for task in ['square','can','lift']:
    t=d['tasks'][task]
    R=np.array([t['raw_binary_trials_real'][p] for p in t['policy_names']],float)
    out=[]
    for nsub in [10,20,40]:
        fails=0;valid=0
        for r in range(200):
            perm=rng.permutation(128); B=perm[:nsub]; A=perm[nsub:]
            prox=R[:,A].mean(1); real=R[:,B].mean(1)
            if np.std(real)==0: continue
            tau=float(stats.kendalltau(prox,real).statistic)
            res=P2.oracle_null_deattenuation(real,tau,n_trials=nsub,n_mc=1000,seed=9000+r,prior='louis_eb')
            valid+=1; fails+=res['verdict']=='GENUINE_PROXY_FAILURE'
        out.append(f"n={nsub}: {100*fails/valid:.1f}%")
    print(task, ' | '.join(out))
