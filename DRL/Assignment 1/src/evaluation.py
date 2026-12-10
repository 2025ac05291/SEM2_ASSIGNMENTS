"""Common-random-number policy evaluation for inventory MDPs."""
import numpy as np

def evaluate(env,policies,trajectories=100,seed=183):
    rng=np.random.default_rng(seed); scenario_ids=rng.choice(3,size=(trajectories,12),p=[.2,.6,.2]); outcomes=np.array([.8,1.,1.2])
    report={}
    for name,result in policies.items():
        rows=[]
        for ep in range(trajectories):
            a=env.initial; purchase=holding=shortage=unmet=dtotal=0.
            for i in range(1,13):
                x=int(result['policy'][i,a//env.delta]); w=int(round(outcomes[scenario_ids[ep,i-1]]*env.demands[i-1]/env.delta)*env.delta)
                inv=max(0,a+x-w); u=max(0,w-a-x); purchase+=env.cost[i-1]*x; holding+=env.h[i-1]*inv; shortage+=env.p[i-1]*u; unmet+=u; dtotal+=w; a=inv
            rows.append((purchase,holding,shortage,purchase+holding+shortage,unmet,dtotal))
        arr=np.asarray(rows); report[name]={"mean_purchasing_cost":float(arr[:,0].mean()),"mean_holding_cost":float(arr[:,1].mean()),"mean_shortage_cost":float(arr[:,2].mean()),"mean_total_cost":float(arr[:,3].mean()),"mean_unmet_demand":float(arr[:,4].mean()),"fulfillment_pct":(100*(arr[:,5]-arr[:,4]).sum()/arr[:,5].sum() if arr[:,5].sum()>0 else None)}
    return report
