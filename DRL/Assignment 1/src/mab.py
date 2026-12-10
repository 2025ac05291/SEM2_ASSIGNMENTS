"""Privacy-safe stationary contextual-segment bandit for the DRL lab assignment."""
from pathlib import Path
import numpy as np
import pandas as pd
import random

SAFE_COLUMNS = ["transaction_amount", "amount_cluster", "merchant_category", "fraud_label", "arm_index"]
FORBIDDEN = {"first", "last", "cc_num", "merchant", "trans_num", "trans_date_trans_time", "gender", "job"}

def prepare_data(path, group=183, output_dir=None):
    """Load only the three permitted source columns, discretize amount, and aggregate valid arms."""
    df = pd.read_csv(path, usecols=lambda c: c in {"amt", "category", "is_fraud"})
    missing = {"amt", "category", "is_fraud"} - set(df.columns)
    if missing: raise ValueError(f"Fraud CSV is missing required columns: {sorted(missing)}")
    df = df.rename(columns={"amt":"transaction_amount", "category":"merchant_category", "is_fraud":"fraud_label"})
    df["transaction_amount"] = pd.to_numeric(df.transaction_amount, errors="coerce")
    df["fraud_label"] = pd.to_numeric(df.fraud_label, errors="coerce")
    bad = df[["transaction_amount", "merchant_category", "fraud_label"]].isna().any(axis=1)
    df = df.loc[~bad].copy()
    if not df.fraud_label.isin([0,1]).all(): raise ValueError("is_fraud must contain only 0/1 labels")
    random.seed(group); np.random.seed(group)
    df["amount_cluster"], edges = pd.qcut(df.transaction_amount, q=3, labels=False, retbins=True, duplicates="drop")
    df["amount_cluster"] = df.amount_cluster.astype(int)
    cats = sorted(df.merchant_category.astype(str).unique())
    cat_map = {v:i for i,v in enumerate(cats)}
    df["merchant_category"] = df.merchant_category.astype(str)
    df["category_index"] = df.merchant_category.map(cat_map)
    M = len(cats)
    df["arm_index"] = df.amount_cluster * M + df.category_index
    # Export only explicitly allowed fields; no source index or identifiers survive.
    safe = df[SAFE_COLUMNS].copy()
    arms = safe.groupby("arm_index", sort=True).agg(transaction_count=("fraud_label","size"), fraud_count=("fraud_label","sum"), mu=("fraud_label","mean")).reset_index()
    arms["amount_cluster"] = arms.arm_index // M
    arms["category_index"] = arms.arm_index % M
    arms["merchant_category"] = arms.category_index.map({v:k for k,v in cat_map.items()})
    arms = arms[["arm_index","amount_cluster","category_index","merchant_category","transaction_count","fraud_count","mu"]]
    if output_dir:
        out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
        safe.to_csv(out/"processed_fraud_safe.csv",index=False)
        arms.to_csv(out/"arm_statistics.csv",index=False)
    info={"G":group,"L_requested":3,"L_actual":len(edges)-1,"M":M,"categories":cats,"edges":edges.tolist(),"n_rows":len(safe),"dropped_rows":int(bad.sum()),"arms":arms}
    return safe, info

class CardFraud:
    """Stationary arm sampler; empirical probabilities are environment-only."""
    def __init__(self, data, seed=None):
        self.groups={int(k):g.fraud_label.to_numpy(dtype=int) for k,g in data.groupby("arm_index")}
        self.arms=np.array(sorted(self.groups),dtype=int); self.rng=np.random.default_rng(seed)
        self.mu=np.array([self.groups[a].mean() for a in self.arms]); self.reset()
    def reset(self): self.counts=np.zeros(len(self.arms),dtype=int); self.q=np.zeros(len(self.arms),dtype=float)
    def step(self, action):
        arm_id=int(action)
        if arm_id not in self.groups: raise ValueError("action must identify a nonempty arm")
        j=int(np.where(self.arms==arm_id)[0][0])
        reward=int(self.rng.choice(self.groups[arm_id]))
        self.counts[j]+=1; self.q[j]+=(reward-self.q[j])/self.counts[j]
        return reward

def experiment(data, info, runs=5, rounds=50000, group=183, c_values=(2,4)):
    """Run independent seed streams per configuration; means are computed across runs."""
    arms=np.array(sorted(data.arm_index.unique())); mu=np.array([data.loc[data.arm_index==a,"fraud_label"].mean() for a in arms])
    m=len(arms); mu_star=mu.max(); optimal=set(np.flatnonzero(mu==mu_star))
    configs=[("Uniform",None), ("Greedy",None)]+[(f"Epsilon-greedy {e:g}",e) for e in (.01,.05,.10)]+[(f"UCB c={c:g}",("ucb",c)) for c in c_values]
    all_results={}; summary=[]
    for ci,(name,param) in enumerate(configs):
        rewards=[]; regrets=[]; optimal_curves=[]
        for run in range(runs):
            seed=group*100000+ci*1000+run*37+1
            rng=np.random.default_rng(seed); env=CardFraud(data,seed+11); env.reset(); Q=np.zeros(m); N=np.zeros(m,dtype=int)
            order=rng.permutation(m); total=0; regret=0.; optn=0; rc=[]; gc=[]; oc=[]
            for t in range(rounds):
                if name=="Uniform": a=int(rng.integers(m))
                elif t<m: a=int(order[t])
                elif name=="Greedy":
                    candidates=np.flatnonzero(Q==Q.max()); a=int(rng.choice(candidates))
                elif isinstance(param,float):
                    if rng.random()<param: a=int(rng.integers(m))
                    else: a=int(rng.choice(np.flatnonzero(Q==Q.max())))
                else:
                    c=param[1]; scores=Q+c*np.sqrt(np.log(t+1)/np.maximum(N,1))
                    a=int(rng.choice(np.flatnonzero(scores==scores.max())))
                r=env.step(int(arms[a])); N[a]+=1; Q[a]+=(r-Q[a])/N[a]
                total+=r; regret+=mu_star-mu[a]; optn+=int(a in optimal)
                rc.append(total); gc.append(regret); oc.append(optn)
            rewards.append(rc); regrets.append(gc); optimal_curves.append(oc)
        mr=np.mean(rewards,axis=0); mg=np.mean(regrets,axis=0); mo=np.mean(optimal_curves,axis=0)
        all_results[name]={"reward":mr,"regret":mg,"optimal_pulls":mo,"runs":runs}
        summary.append({"configuration":name,"mean_final_cumulative_reward":float(mr[-1]),"mean_final_pseudo_regret":float(mg[-1]),"optimal_arm_pull_pct":float(mo[-1]/rounds*100)})
    return all_results,pd.DataFrame(summary)
