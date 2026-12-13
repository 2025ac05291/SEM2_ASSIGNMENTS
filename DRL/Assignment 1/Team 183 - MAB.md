# Group 183 — Multi-Armed Bandit: Credit-Card Fraud Investigation

## Assignment Overview

This report covers Part 1 of the lab: modeling credit-card fraud investigation as a stationary multi-armed bandit. It prepares privacy-safe amount/category arms, implements the CardFraud environment and Uniform, Greedy, ε-Greedy, and UCB strategies, then compares reward, pseudo-regret, optimal-arm allocation, and learning curves across repeated runs.

## Formulation

Each pull allocates one investigation to an amount-cluster/category segment and reveals a binary fraud outcome. There is no evolving state that controls future transition dynamics, so a sequential MDP is unnecessary. This is not transaction classification: the objective is to schedule investigation effort toward segments with higher empirical fraud probability.

For arm *k*, the environment samples a transaction uniformly with replacement and returns reward +1 for fraud and 0 otherwise. The policy updates its sample-average estimate after each observation: `Q(k) ← Q(k) + (R − Q(k))/N(k)`, with the current pull included in `N(k)`. The empirical `μₖ` values are environment/evaluation data only and are not provided to learning policies. Pseudo-regret is `Σ(μ* − μ_selected)`; it is not calculated from realized rewards.

## Commented Source Code

The following commented, modular source files implement data preparation, the environment, policies, experiment metrics, plotting, and the command-line entry point. These are the same files used by the standalone runner.

Reference code base: [SEM2_ASSIGNMENTS — DRL/Assignment 1 at the specified commit](https://github.com/2025ac05291/SEM2_ASSIGNMENTS/tree/a0ee4e06d3d8badfc40c3c9e2b72ce3456e47d86/DRL/Assignment%201).

#### `src/mab.py`

```python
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
```

#### `src/plots.py`

```python
"""Pillow-based plots; produces PNGs without a heavy plotting dependency."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
COLORS=['#2563eb','#dc2626','#059669','#9333ea','#ea580c','#0891b2','#4f46e5','#be123c']
def font(size=14):
 try:return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',size)
 except:return ImageFont.load_default()
def line_plot(series,path,title,ylabel):
 W,H=1400,760; im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im); left,top,right,bottom=100,55,1320,640
 d.text((left,15),title,font=font(26),fill='#111827'); d.line((left,top,left,bottom),fill='#333',width=2); d.line((left,bottom,right,bottom),fill='#333',width=2)
 vals=np.concatenate([np.asarray(v) for v in series.values()]); vmax=max(float(vals.max()),1); n=len(next(iter(series.values())))
 for q in range(6):
  y=bottom-(bottom-top)*q/5; d.line((left,y,right,y),fill='#e5e7eb'); d.text((10,y-8),f'{vmax*q/5:.0f}',font=font(14),fill='#333')
 for i,(name,v) in enumerate(series.items()):
  arr=np.asarray(v); pts=[]
  for j in np.linspace(0,n-1,min(700,n)).astype(int): pts.append((int(left+(right-left)*j/max(n-1,1)),int(bottom-(bottom-top)*float(arr[j])/vmax)))
  d.line(pts,fill=COLORS[i%len(COLORS)],width=3); x=left+(i%4)*300; y=680+(i//4)*30; d.line((x,y+8,x+30,y+8),fill=COLORS[i%len(COLORS)],width=4); d.text((x+38,y),name,font=font(15),fill='#111')
 d.text((left,bottom+8),'Round 1',font=font(14),fill='#333'); d.text((right-80,bottom+8),f'Round {n:,}',font=font(14),fill='#333'); label=Image.new('RGBA',(260,28),(255,255,255,0)); ImageDraw.Draw(label).text((2,2),ylabel,font=font(15),fill='#333'); label=label.rotate(90,expand=True); im.paste(label,(55,(H-label.height)//2),label)
 im.save(path)
def heatmap(matrix,path,title,x_values=None,y_values=None,x_label='Inventory state',y_label='Month'):
 a=np.asarray(matrix,float); H=max(450,40*a.shape[0]); W=1100; im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im); top,left=70,120; right=W-25; bottom=H-95; cw=(right-left)/a.shape[1]; ch=(bottom-top)/a.shape[0]; lo,hi=float(a.min()),float(a.max()); span=max(hi-lo,1e-12)
 d.text((left,18),title,font=font(22),fill='#111')
 for r in range(a.shape[0]):
  for c in range(a.shape[1]):
   z=(a[r,c]-lo)/span; color=(int(245*(1-z)+37*z),int(245*(1-z)+99*z),int(245*(1-z)+235*z)); x0=left+c*cw; y0=top+r*ch; d.rectangle((x0,y0,x0+cw+1,y0+ch+1),fill=color)
 xticks=np.linspace(0,a.shape[1]-1,min(a.shape[1],10)).astype(int)
 for c in xticks:
  value=x_values[c] if x_values is not None else c
  d.text((left+c*cw, bottom+5),str(value),font=font(12),fill='#111')
 yticks=np.arange(a.shape[0])
 if len(yticks)>12: yticks=np.linspace(0,a.shape[0]-1,12).astype(int)
 for r in yticks:
  value=y_values[r] if y_values is not None else r
  d.text((75,top+r*ch),str(value),font=font(12),fill='#111')
 d.text((left,bottom+33),x_label,font=font(14),fill='#111'); d.text((10,top+5),y_label,font=font(14),fill='#111')
 d.text((W-75,top),f'{hi:.3g}',font=font(12),fill='#111'); d.text((W-75,bottom-15),f'{lo:.3g}',font=font(12),fill='#111')
 im.save(path)

def plot_curves(results,outdir):
 out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
 line_plot({k:v['reward'] for k,v in results.items()},out/'mab_mean_reward.png','Mean cumulative reward','Mean reward')
 line_plot({k:v['regret'] for k,v in results.items()},out/'mab_mean_pseudo_regret.png','Mean cumulative pseudo-regret','Pseudo-regret')
def plot_heatmaps(product,result,env,outdir,suffix=''):
 out=Path(outdir); heatmap(result['policy'][1:13],out/f'{product}_order{suffix}.png',f'{product}: optimal order quantity {suffix}',x_values=np.arange(result['policy'].shape[1])*env.delta,y_values=np.arange(1,13),x_label='Opening inventory (units)',y_label='Month')
 heatmap(result['V'][1:13],out/f'{product}_value{suffix}.png',f'{product}: optimal state value {suffix}',x_values=np.arange(result['V'].shape[1])*env.delta,y_values=np.arange(1,13),x_label='Opening inventory (units)',y_label='Month')

def plot_convergence(product, vi, pi, outdir):
    """Plot Bellman value-change diagnostics on a log scale for readability."""
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    series={'Value Iteration':np.asarray(vi['changes'],float),'Policy Iteration evaluation':np.asarray(pi['changes'],float)}
    W,H=1100,620; im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im); left,top,right,bottom=105,65,1040,510
    d.text((left,18),f'{product}: convergence diagnostics (log scale)',font=font(25),fill='#111827'); maxv=max(float(x.max()) for x in series.values()); high=np.ceil(np.log10(max(maxv,1e-4))); low=-4.0; xmax=max(map(len,series.values()))
    for k in range(int(high-low)+1):
        lv=high-k; y=top+(bottom-top)*k/(high-low); d.line((left,y,right,y),fill='#e5e7eb'); d.text((12,y-8),f'1e{int(lv)}',font=font(13),fill='#333')
    threshold_y=top+(bottom-top)*(high-(-3))/(high-low)
    if top<=threshold_y<=bottom:
        d.line((left,threshold_y,right,threshold_y),fill='#16a34a',width=2); d.text((right-110,threshold_y-18),'theta=1e-3',font=font(12),fill='#15803d')
    for ix,(name,arr) in enumerate(series.items()):
        pts=[]
        for j,v in enumerate(arr):
            lv=np.log10(max(float(v),1e-4)); y=top+(bottom-top)*(high-lv)/(high-low); x=left+(right-left)*j/max(xmax-1,1); pts.append((int(x),int(y)))
        if len(pts)>1:d.line(pts,fill=COLORS[ix],width=3)
        else:d.ellipse((pts[0][0]-4,pts[0][1]-4,pts[0][0]+4,pts[0][1]+4),fill=COLORS[ix])
        d.line((left+ix*360,bottom+55,left+ix*360+28,bottom+55),fill=COLORS[ix],width=4); d.text((left+ix*360+36,bottom+45),name,font=font(15),fill='#111')
    d.text((left,bottom+10),'Sweep 1',font=font(13),fill='#333');d.text((right-90,bottom+10),f'Sweep {xmax}',font=font(13),fill='#333')
    im.save(out/f'{product}_convergence.png')
```

#### `run_mab.py`

```python
#!/usr/bin/env python3
"""Run Group 183 MAB experiments from the supplied fraud CSV."""
import argparse, json, platform, random
from pathlib import Path
import numpy as np, pandas as pd
from PIL import __version__ as pillow_version
from datetime import datetime, timezone
from src.plots import plot_curves
from src.mab import prepare_data, experiment

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--group',type=int,default=183); p.add_argument('--runs',type=int,default=5); p.add_argument('--rounds',type=int,default=50000); p.add_argument('--output-dir',required=True); a=p.parse_args()
 out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); random.seed(a.group); np.random.seed(a.group)
 df,info=prepare_data(a.data,a.group,out); results,summary=experiment(df,info,a.runs,a.rounds,a.group)
 summary.to_csv(out/'mab_comparison.csv',index=False)
 plot_curves(results,out)
 pd.DataFrame({'round':range(1,a.rounds+1),**{f'{k}_reward':v['reward'] for k,v in results.items()},**{f'{k}_regret':v['regret'] for k,v in results.items()}}).to_csv(out/'mab_mean_curves.csv',index=False)
 json.dump({'group':a.group,'base_seed_calls':'random.seed(183); numpy.random.seed(183)','python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'pillow':pillow_version,'created_utc':datetime.now(timezone.utc).isoformat(),'runs':a.runs,'rounds':a.rounds,'seed_schedule':'group*100000 + config_index*1000 + run_index*37 + 1','L_requested':3,'L_actual':info['L_actual'],'invalid_rows_dropped':info['dropped_rows'],'tie_breaking':'uniform random among exact ties','mu_star':float(df.groupby('arm_index').fraud_label.mean().max()),'amount_edges':info['edges'],'M':info['M'],'valid_arms':len(info['arms'])},open(out/'mab_run_config.json','w'),indent=2)
 print(summary.to_string(index=False)); print('Valid arms:',len(info['arms']),'M:',info['M'],'amount cuts:',info['edges'])
if __name__=='__main__': main()
```

## Implementation Details

### Task 1: Dataset and environment design

The input is restricted to `amt`, `category`, and `is_fraud`; identifying and unrelated fields are not loaded. Amounts are quantile-discretized, categories and clusters are zero-indexed, and `arm_index = cluster_index × M + category_index`. Empty arms are omitted. The processed output is privacy-safe and contains only the five assignment-approved fields.

### Environment API and reward update

`CardFraud.reset()` clears per-run counts and estimates. `step(action)` samples one transaction uniformly with replacement from the selected valid arm and returns +1 for fraud or 0 otherwise. The selected estimate is updated with the sample-average rule, with N including the current pull. Empirical arm probabilities are used only by the environment and evaluation, never by action selection.

### Required dataset outputs

With L=3 quantile clusters and M=14 merchant categories, there are 42 valid nonempty arms. The amount cut points are 20.89 and 70.41. The privacy-safe sample, cluster ranges, and arm statistics follow.

### First 10 privacy-safe processed rows

| Transaction amount | Amount cluster | Merchant category | Fraud label | Arm index |
| --- | --- | --- | --- | --- |
| 2.86 | 0 | personal_care | 0 | 10 |
| 29.84 | 1 | personal_care | 0 | 24 |
| 41.28 | 1 | health_fitness | 0 | 19 |
| 60.05 | 1 | misc_pos | 0 | 23 |
| 3.19 | 0 | travel | 0 | 13 |
| 19.55 | 0 | kids_pets | 0 | 7 |
| 133.93 | 2 | health_fitness | 0 | 33 |
| 10.37 | 0 | personal_care | 0 | 10 |
| 4.37 | 0 | shopping_pos | 0 | 12 |
| 66.54 | 1 | food_dining | 0 | 15 |

### Amount-cluster ranges

| Cluster | Observed amount range |
| --- | --- |
| 0 | [1.00, 20.89) |
| 1 | [20.89, 70.41) |
| 2 | [70.41, 22,768.11] |

### Transaction counts and empirical fraud probabilities by arm

These probabilities are reported for evaluation and environment definition; they are hidden from all policies.

| Arm | Cluster | Category index | Merchant category | Transactions | Frauds | μₖ |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | entertainment | 11,445 | 0 | 0.000000 |
| 1 | 0 | 1 | food_dining | 13,153 | 0 | 0.000000 |
| 2 | 0 | 2 | gas_transport | 153 | 144 | 0.941176 |
| 3 | 0 | 3 | grocery_net | 1,030 | 41 | 0.039806 |
| 4 | 0 | 4 | grocery_pos | 36 | 0 | 0.000000 |
| 5 | 0 | 5 | health_fitness | 10,701 | 32 | 0.002990 |
| 6 | 0 | 6 | home | 13,023 | 0 | 0.000000 |
| 7 | 0 | 7 | kids_pets | 11,153 | 43 | 0.003855 |
| 8 | 0 | 8 | misc_net | 15,558 | 0 | 0.000000 |
| 9 | 0 | 9 | misc_pos | 18,475 | 39 | 0.002111 |
| 10 | 0 | 10 | personal_care | 14,679 | 27 | 0.001839 |
| 11 | 0 | 11 | shopping_net | 26,822 | 0 | 0.000000 |
| 12 | 0 | 12 | shopping_pos | 34,129 | 0 | 0.000000 |
| 13 | 0 | 13 | travel | 14,897 | 40 | 0.002685 |
| 14 | 1 | 0 | entertainment | 13,702 | 0 | 0.000000 |
| 15 | 1 | 1 | food_dining | 16,844 | 0 | 0.000000 |
| 16 | 1 | 2 | gas_transport | 38,494 | 10 | 0.000260 |
| 17 | 1 | 3 | grocery_net | 14,362 | 0 | 0.000000 |
| 18 | 1 | 4 | grocery_pos | 8,663 | 0 | 0.000000 |
| 19 | 1 | 5 | health_fitness | 13,847 | 20 | 0.001444 |
| 20 | 1 | 6 | home | 20,931 | 0 | 0.000000 |
| 21 | 1 | 7 | kids_pets | 23,854 | 22 | 0.000922 |
| 22 | 1 | 8 | misc_net | 3,875 | 0 | 0.000000 |
| 23 | 1 | 9 | misc_pos | 8,805 | 16 | 0.001817 |
| 24 | 1 | 10 | personal_care | 14,604 | 43 | 0.002944 |
| 25 | 1 | 11 | shopping_net | 3,719 | 0 | 0.000000 |
| 26 | 1 | 12 | shopping_pos | 3,408 | 0 | 0.000000 |
| 27 | 1 | 13 | travel | 148 | 0 | 0.000000 |
| 28 | 2 | 0 | entertainment | 14,957 | 59 | 0.003945 |
| 29 | 2 | 1 | food_dining | 9,271 | 54 | 0.005825 |
| 30 | 2 | 2 | gas_transport | 17,723 | 0 | 0.000000 |
| 31 | 2 | 3 | grocery_net | 4,034 | 0 | 0.000000 |
| 32 | 2 | 4 | grocery_pos | 43,854 | 485 | 0.011059 |
| 33 | 2 | 5 | health_fitness | 12,126 | 0 | 0.000000 |
| 34 | 2 | 6 | home | 18,391 | 67 | 0.003643 |
| 35 | 2 | 7 | kids_pets | 13,685 | 0 | 0.000000 |
| 36 | 2 | 8 | misc_net | 7,934 | 267 | 0.033653 |
| 37 | 2 | 9 | misc_pos | 7,294 | 17 | 0.002331 |
| 38 | 2 | 10 | personal_care | 10,044 | 0 | 0.000000 |
| 39 | 2 | 11 | shopping_net | 11,238 | 506 | 0.045026 |
| 40 | 2 | 12 | shopping_pos | 12,254 | 213 | 0.017382 |
| 41 | 2 | 13 | travel | 2,404 | 0 | 0.000000 |

The maximum empirical arm probability was μ* = 0.941176. Optimal arm(s): 2. All ties at the maximum are counted in optimal-arm pull percentages.

### Task 2: Random and Greedy strategies

- **Uniform:** sample a valid arm uniformly beginning on round one.
- **Greedy:** pull every valid arm once in seeded random order, then select an arm with the highest estimated value; ties are broken randomly.

### Task 3: Controlled exploration

### Epsilon-greedy configurations

- **Epsilon-greedy:** ε = 0.01, 0.05, and 0.10; every valid arm is pulled once before exploitation/exploration.

Each epsilon-greedy configuration initializes every valid arm once and then explores uniformly with probability ε; otherwise it selects a maximum estimated-value arm. The resulting reward, pseudo-regret, and optimal-arm pull allocation are included in Task 5.

### Task 4: Confidence-based strategy

### UCB configurations

- **UCB:** `Q(k) + c√(ln(t)/N(k))` using pre-selection estimates/counts; c = 2 and 4. Every valid arm is initialized once.

The implementation uses zero-based loop index t and evaluates `Q(k) + c√(ln(t+1)/N(k))` after initialization; this is the 1-based round count in the logarithm. Counts and estimates are taken before the current selection. The comparison of c=2 and c=4 appears in Task 5.

## Representative Iteration Outputs

### Greedy warm-up pulls

The first 10 seeded Greedy initialization pulls are shown below as representative output. The complete run has 50,000 rounds; the report does not print all iterations.

It is generated using the recorded Greedy configuration/run seed; Q is updated from the observed reward after each pull. It is not the full 50,000-round trace.

| Round | Arm | Amount cluster | Merchant category | Reward | Updated Q for pulled arm |
| ---: | ---: | ---: | --- | ---: | ---: |
| 1 | 6 | 0 | home | 0 | 0.0000 |
| 2 | 36 | 2 | misc_net | 0 | 0.0000 |
| 3 | 27 | 1 | travel | 0 | 0.0000 |
| 4 | 14 | 1 | entertainment | 0 | 0.0000 |
| 5 | 31 | 2 | grocery_net | 0 | 0.0000 |
| 6 | 16 | 1 | gas_transport | 0 | 0.0000 |
| 7 | 30 | 2 | gas_transport | 0 | 0.0000 |
| 8 | 0 | 0 | entertainment | 0 | 0.0000 |
| 9 | 39 | 2 | shopping_net | 0 | 0.0000 |
| 10 | 1 | 0 | food_dining | 0 | 0.0000 |

## Convergence Plots

Mean curves are generated from all runs; each plotted point is the across-run mean. The plots show the required cumulative reward and cumulative pseudo-regret without printing all 50,000 iterations.

![Mean cumulative reward by round](outputs/mab/mab_mean_reward.png)

![Mean cumulative pseudo-regret by round](outputs/mab/mab_mean_pseudo_regret.png)

## Results

### Task 5: Comparative performance analysis

The task was modeled as a stationary investigation-scheduling bandit using 555,719 transactions, 14 merchant categories, 42 valid arms, and 5 independent runs of 50,000 rounds per strategy. Greedy had the highest mean reward (47,020.80) and the lowest mean pseudo-regret (38.59) in this seeded dataset. The result is dataset- and seed-specific.

| Strategy | Mean final cumulative reward | Mean final cumulative pseudo-regret | Pulls to any optimal arm |
| --- | --- | --- | --- |
| Uniform | 1,347.60 | 45,710.30 | 2.40% |
| Greedy | 47,020.80 | 38.59 | 99.92% |
| Epsilon-greedy 0.01 | 46,572.40 | 488.43 | 98.96% |
| Epsilon-greedy 0.05 | 44,755.60 | 2,316.32 | 95.05% |
| Epsilon-greedy 0.1 | 42,373.40 | 4,660.71 | 90.05% |
| UCB c=2 | 45,280.40 | 1,794.77 | 96.17% |
| UCB c=4 | 40,406.20 | 6,660.01 | 85.78% |

## Comparative Analysis

### Interpretation

Greedy achieved both the highest mean final reward (47,020.80) and lowest mean final pseudo-regret (38.59). It identified the maximum-risk segment (arm 2: cluster 0, gas_transport; μ=0.941176) and allocated 99.92% of pulls to an optimal arm. Uniform allocation spent most pulls on lower-risk segments. Here the seeded initialization exposed a highly informative segment early, which let Greedy perform very well. Greedy can fail when fraud is rare: an early zero can suppress a truly risky arm while a lucky arm receives most later pulls. Increasing epsilon consumed more rounds on exploration and reduced reward in these runs. UCB with c=4 explored more broadly and had greater regret than c=2 in this dataset.

If fraud probabilities change over time, stationary sample averages may lag behind the current rates. Fixed epsilon continues to explore; Greedy and ordinary UCB may need discounted estimates, sliding windows, or change detection to adapt.

## Reproducibility

### Group and run settings

Group configuration: G=183, `random.seed(183)`, and `numpy.random.seed(183)`. Each configuration ran 5 independent streams for 50,000 rounds including initialization. The loop uses zero-based indices t=0,…,49,999; for initialized policies, rounds t=0,…,41 pull each arm once, and UCB is first evaluated at t=42 using ln(t+1), the 1-based round count. UCB counts and estimates are read before the current selection. Seed schedule: `group*100000 + config_index*1000 + run_index*37 + 1`. Estimates/counts and environment counts reset before each independent run. Ties were broken uniformly at random. Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, Pillow 13.0.0.

MAB amount clusters: L=3. Merchant category count: M=14. Strategies: Uniform, Greedy, ε=0.01/0.05/0.10, UCB c=2/4. Every run uses 50,000 rounds inclusive of warm-up and five independent seed streams per configuration. The full seed schedule and package versions are stated above.

### Artifacts

- Complete executable implementation and generated tables/figures: [`Python notebooks consolidated/Team_183_MAB.ipynb`](https://github.com/2025ac05291/SEM2_ASSIGNMENTS/blob/main/DRL/Assignment%201/executed%20Python%20notebooks/Team_183_MAB.ipynb).
- Privacy-safe processed data: [`outputs/mab/processed_fraud_safe.csv`](outputs/mab/processed_fraud_safe.csv).
- Arm statistics: [`outputs/mab/arm_statistics.csv`](outputs/mab/arm_statistics.csv).
- Strategy table and learning-curve series: `outputs/mab/mab_comparison.csv` and `outputs/mab/mab_mean_curves.csv`. The standalone modular implementation is in [`Modular Project/src/mab.py`](Modular%20Project/src/mab.py) and [`Modular Project/src/plots.py`](Modular%20Project/src/plots.py).

## Taxila Prayogshala Proof

Screenshot evidence for the Multi-Armed Bandit assignment:

![Team 183 Multi-Armed Bandit Prayogshala proof](Taxila%20Prayogshala%20proof/Team%20183%20-%20MAB.md.png)
