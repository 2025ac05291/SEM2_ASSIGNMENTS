"""Synchronous finite-horizon Value Iteration and iterative Policy Iteration."""
import time
import numpy as np

def solve_vi(env,theta=1e-3):
    start=time.perf_counter(); V=np.zeros((14,env.C//env.delta+1)); policy=np.zeros_like(V,dtype=int); changes=[]; sweeps=0
    while True:
        new=V.copy(); change=0.
        for i in range(12,0,-1):
            for j in range(V.shape[1]):
                a=j*env.delta; acts=env.get_valid_actions((i,a)); vals=[]
                for x in acts: vals.append(sum(prob*(r+V[i+1,inv//env.delta]) for inv,prob,r,_ in env.model((i,a),x)))
                new[i,j]=max(vals); policy[i,j]=acts[int(np.argmax(vals))]
                change=max(change,abs(new[i,j]-V[i,j]))
        V=new; sweeps+=1; changes.append(change)
        if change<theta: break
    # final greedy extraction against converged values; deterministic smallest action on ties
    for i in range(1,13):
        for j in range(V.shape[1]):
            a=j*env.delta; acts=env.get_valid_actions((i,a)); vals=[sum(p*(r+V[i+1,inv//env.delta]) for inv,p,r,_ in env.model((i,a),x)) for x in acts]; policy[i,j]=acts[int(np.argmax(vals))]
    return {"V":V,"policy":policy,"sweeps":sweeps,"final_change":changes[-1],"changes":changes,"runtime":time.perf_counter()-start}

def solve_pi(env,theta=1e-3):
    start=time.perf_counter(); V=np.zeros((14,env.C//env.delta+1)); policy=np.zeros_like(V,dtype=int)
    for i in range(1,13):
        for j in range(V.shape[1]): policy[i,j]=env.get_valid_actions((i,j*env.delta))[0]
    sweeps=0; changes=[]; improvements=0
    while True:
        while True:
            new=V.copy(); change=0.
            for i in range(12,0,-1):
                for j in range(V.shape[1]):
                    a=j*env.delta; x=int(policy[i,j]); val=sum(p*(r+V[i+1,inv//env.delta]) for inv,p,r,_ in env.model((i,a),x)); new[i,j]=val; change=max(change,abs(val-V[i,j]))
            V=new; sweeps+=1; changes.append(change)
            if change<theta: break
        stable=True; improvements+=1
        for i in range(1,13):
            for j in range(V.shape[1]):
                a=j*env.delta; acts=env.get_valid_actions((i,a)); vals=[sum(p*(r+V[i+1,inv//env.delta]) for inv,p,r,_ in env.model((i,a),x)) for x in acts]; best=acts[int(np.argmax(vals))]
                if best!=policy[i,j]: policy[i,j]=best; stable=False
        if stable: break
    return {"V":V,"policy":policy,"improvement_iterations":improvements,"evaluation_sweeps":sweeps,"changes":changes,"runtime":time.perf_counter()-start}
