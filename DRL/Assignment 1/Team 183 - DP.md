# Group 183 — Dynamic Programming: Inventory Management

## Formulation

State is `(month i, opening inventory a)` for i=1,…,12; month 13 is terminal with value zero. Inventory and order quantities lie on multiples of Δ. Feasible action x satisfies `0 ≤ x ≤ min(Xmax, C − a)`. Capacity is twice the maximum observed monthly demand, Xmax is the floor-to-Δ multiple of the ceiling of 75% of average monthly demand, initial inventory is 50% of average monthly demand rounded to the nearest multiple, and demand outcomes are rounded to the nearest multiple. Δ=10 unless a capacity or order bound would round to zero, in which case Δ is reduced as needed. Values use Python nearest rounding (ties to even).

For nominal demand dᵢ, low/normal/high demand is 0.8dᵢ/dᵢ/1.2dᵢ with probabilities 0.2/0.6/0.2; identical rounded outcomes have their probabilities combined. Transition: `a′ = max(0, a + x − w)`. Ending inventory `I=max(0,a+x−w)`, unmet demand `U=max(0,w−a−x)`, holding rate `hᵢ=0.05cᵢ`, and shortage penalty `pᵢ=2cᵢ`. Immediate cost is `cᵢx + hᵢI + pᵢU`; reward is negative cost, γ=1.

## Commented Source Code

The following modular, documented source files implement data preparation, the inventory environment, Value Iteration, Policy Iteration, common-random-number evaluation, plots, and the CLI.

#### `src/inventory.py`

```python
"""Inventory data preparation and finite-horizon stochastic inventory MDP."""
from pathlib import Path
import math, random
import numpy as np
import pandas as pd

MAPPING={"ProductName":"Product","OrderItemQuantity":"Quantity Ordered","PerUnitPrice":"Cost per Unit","OrderDate":"OrderDate"}
def prepare_inventory(path, group=183, output_dir=None):
    df=pd.read_csv(path)
    missing=set(MAPPING)-set(df.columns)
    if missing: raise ValueError(f"Inventory CSV is missing columns required by documented mapping: {sorted(missing)}")
    df=df.rename(columns=MAPPING)
    df["OrderDate"]=pd.to_datetime(df.OrderDate,format="%d-%b-%y",errors="coerce")
    invalid=df.OrderDate.isna()
    if invalid.any(): raise ValueError(f"{invalid.sum()} OrderDate values do not parse as %d-%b-%y")
    df["Quantity Ordered"]=pd.to_numeric(df["Quantity Ordered"],errors="coerce")
    df["Cost per Unit"]=pd.to_numeric(df["Cost per Unit"],errors="coerce")
    # No values missing in inspected file. If that changes, impute demand with 0 and cost with product median.
    missing_d=int(df["Quantity Ordered"].isna().sum()); missing_c=int(df["Cost per Unit"].isna().sum())
    df["Quantity Ordered"]=df["Quantity Ordered"].fillna(0)
    df["Cost per Unit"]=df["Cost per Unit"].fillna(df.groupby("Product")["Cost per Unit"].transform("median"))
    df["month"]=df.OrderDate.dt.to_period("M").astype(str)
    monthly=df.groupby(["Product","month"],as_index=False).agg(demand=("Quantity Ordered","sum"),unit_cost=("Cost per Unit","mean"))
    # Use the 12 latest calendar months present in the verified data, filling absent product-month demand with 0.
    latest=pd.Period(monthly.month.max(),freq="M")
    all_months=[str(x) for x in pd.period_range(end=latest,periods=12,freq="M")]
    rng=random.Random(group); products=sorted(monthly.Product.unique()); selected=sorted(rng.sample(products,min(2,len(products))))
    output={}
    for p in selected:
        sub=monthly[monthly.Product==p].set_index("month").reindex(all_months)
        demand=sub.demand.fillna(0).to_numpy(float)
        # Carry nearest available product monthly mean cost for months with no observations.
        costs=sub.unit_cost.ffill().bfill().to_numpy(float)
        output[p]={"months":all_months,"demand":demand,"cost":costs}
    if output_dir:
        out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
        monthly[monthly.Product.isin(selected)].to_csv(out/"selected_product_monthly.csv",index=False)
    return output,{"mapping":MAPPING,"missing_demand":missing_d,"missing_cost":missing_c,"date_min":str(df.OrderDate.min().date()),"date_max":str(df.OrderDate.max().date()),"calendar_month_count":int(df.month.nunique()),"selected_products":selected,"selected_months":all_months,"missing_product_month_demand_filled_zero":True,"missing_month_cost_carried_nearest":True}

class InventoryMDP:
    def __init__(self,demand,cost,delta=10,shortage_multiplier=2.0):
        self.demand=np.asarray(demand,float); self.cost=np.asarray(cost,float); self.T=12
        if len(self.demand)!=12 or len(self.cost)!=12: raise ValueError("Exactly 12 monthly demand/cost values required")
        avg=float(np.mean(self.demand)); mx=float(np.max(self.demand));
        while delta>1 and (math.floor(2*mx/delta)==0 or math.floor(math.ceil(.75*avg)/delta)==0): delta-=1
        self.delta=int(delta); self.C=max(self.delta,math.floor(2*mx/self.delta)*self.delta); self.Xmax=max(self.delta,math.floor(math.ceil(.75*avg)/self.delta)*self.delta)
        self.initial=int(round(.5*avg/self.delta)*self.delta); self.demands=np.array([int(round(d/self.delta)*self.delta) for d in self.demand])
        self.h=.05*self.cost; self.p=shortage_multiplier*self.cost
    def get_valid_actions(self,state):
        i,a=state
        if i<1 or i>12: return [0]
        cap=min(self.Xmax,self.C-a)
        return list(range(0,int(cap//self.delta)*self.delta+1,self.delta))
    def model(self,state,action):
        i,a=state
        if action not in self.get_valid_actions(state): raise ValueError("infeasible order action")
        di=self.demands[i-1]; ci=self.cost[i-1]; outcomes={int(round(k*di/self.delta)*self.delta):q for k,q in []}
        grouped={}
        for mult,prob in ((.8,.2),(1.,.6),(1.2,.2)):
            w=int(round(mult*di/self.delta)*self.delta); inv=max(0,a+action-w); unmet=max(0,w-a-action)
            rew=-(ci*action+self.h[i-1]*inv+self.p[i-1]*unmet)
            grouped.setdefault(inv,[]).append((prob,rew,w,unmet,inv))
        return [(inv,sum(x[0] for x in xs),sum(x[0]*x[1] for x in xs)/sum(x[0] for x in xs),xs) for inv,xs in grouped.items()]
    def reset(self,seed=None): self.rng=np.random.default_rng(seed); self.state=(1,self.initial); return self.state
    def step(self,action):
        i,a=self.state
        if action not in self.get_valid_actions(self.state): raise ValueError("infeasible order action")
        di=self.demands[i-1]; scenario=int(self.rng.choice(3,p=[.2,.6,.2])); w=int(round([.8,1.,1.2][scenario]*di/self.delta)*self.delta)
        inv=max(0,a+action-w); unmet=max(0,w-a-action); c=self.cost[i-1]*action+self.h[i-1]*inv+self.p[i-1]*unmet
        self.state=(i+1,inv); return self.state,-float(c),i==12,{"purchase":self.cost[i-1]*action,"holding":self.h[i-1]*inv,"shortage":self.p[i-1]*unmet,"unmet":unmet,"demand":w}
```

#### `src/dynamic_programming.py`

```python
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
```

#### `src/evaluation.py`

```python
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

#### `run_dp.py`

```python
#!/usr/bin/env python3
"""Run independent per-product inventory MDPs using Group 183 settings."""
import argparse,json,platform,random
from pathlib import Path
import numpy as np,pandas as pd
from PIL import __version__ as pillow_version
from datetime import datetime, timezone
from src.plots import plot_heatmaps, plot_convergence
from src.inventory import prepare_inventory,InventoryMDP
from src.dynamic_programming import solve_vi,solve_pi
from src.evaluation import evaluate

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--group',type=int,default=183); p.add_argument('--trajectories',type=int,default=100); p.add_argument('--output-dir',required=True); a=p.parse_args(); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); random.seed(a.group); np.random.seed(a.group)
 products,meta=prepare_inventory(a.data,a.group,out); summaries=[]; values={}
 for product,d in products.items():
  env=InventoryMDP(d['demand'],d['cost']); vi=solve_vi(env); pi=solve_pi(env); evals=evaluate(env,{'VI':vi,'PI':pi},a.trajectories,a.group)
  values[product]={'VI':vi,'PI':pi,'env':env,'evaluation':evals}
  plot_heatmaps(product,vi,env,out)
  plot_convergence(product,vi,pi,out)
  max_len=max(len(vi['changes']),len(pi['changes']))
  pd.DataFrame({'sweep':range(1,max_len+1),'VI_max_value_change':list(vi['changes'])+[np.nan]*(max_len-len(vi['changes'])),'PI_evaluation_max_value_change':list(pi['changes'])+[np.nan]*(max_len-len(pi['changes']))}).to_csv(out/f'{product}_convergence.csv',index=False)
  for alg,res in [('VI',vi),('PI',pi)]:
   summaries.append({'product':product,'algorithm':alg,'bellman_update_sweeps':res.get('sweeps',res.get('evaluation_sweeps')),'improvement_iterations':res.get('improvement_iterations',None),'evaluation_sweeps':res.get('evaluation_sweeps',None),'runtime_seconds':res['runtime'],'final_value_change':res.get('final_change',None),'initial_state_value':float(res['V'][1,env.initial//env.delta]),**evals[alg], 'capacity':env.C,'initial_inventory':env.initial,'Xmax':env.Xmax,'Delta':env.delta})
  pd.DataFrame(vi['V'][1:13]).to_csv(out/f'{product}_VI_values.csv',index=False); pd.DataFrame(vi['policy'][1:13]).to_csv(out/f'{product}_VI_policy.csv',index=False); pd.DataFrame(pi['V'][1:13]).to_csv(out/f'{product}_PI_values.csv',index=False); pd.DataFrame(pi['policy'][1:13]).to_csv(out/f'{product}_PI_policy.csv',index=False)
 # Increased shortage penalty stress test for first selected product.
 product=next(iter(products)); d=products[product]; stress=InventoryMDP(d['demand'],d['cost'],shortage_multiplier=5); stress_res=solve_vi(stress); pd.DataFrame(stress_res['policy'][1:13]).to_csv(out/f'{product}_shortage5_policy.csv',index=False)
 plot_heatmaps(product,stress_res,stress,out,suffix='_shortage5')
 pd.DataFrame(summaries).to_csv(out/'dp_comparison.csv',index=False)
 json.dump({'group':a.group,'base_seed_calls':'random.seed(183); numpy.random.seed(183)','python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'pillow':pillow_version,'created_utc':datetime.now(timezone.utc).isoformat(),'trajectories':a.trajectories,'seed':a.group,'selection':'sorted product list sampled without replacement using random.Random(group), then sorted for display','data':meta,'shortage_stress_product':product,'shortage_multiplier':5},open(out/'dp_run_config.json','w'),indent=2)
 print(pd.DataFrame(summaries).to_string(index=False)); print('Products:',meta['selected_products'],'date range:',meta['date_min'],'to',meta['date_max'])
if __name__=='__main__': main()
```

## Implementation Details

### Data preparation and selected products

The dataset fields were mapped as follows: `ProductName` → Product, `OrderItemQuantity` → Quantity Ordered, `PerUnitPrice` → Cost per Unit, and `OrderDate` was parsed as the usable date field with format `%d-%b-%y`. The date range was 2013-06-21 through 2017-11-01, covering 25 observed calendar months. All mapped dates parsed successfully; missing demand values: 0; missing cost values: 0.

Demand was summed by product and month; monthly average unit cost was computed over observed rows. Missing demand values would be filled with zero, while missing costs would use the product median. In the 12-month model horizon, absent product-month observations were assigned zero demand and their cost was carried from the nearest observed product-month. Product selection used `random.Random(183)` to sample without replacement from the sorted product list; selected names were then sorted for display. Each product was modeled independently, with no shared warehouse capacity or budget.

The model horizon is the latest 12 contiguous calendar months present: 2016-12 through 2017-11.

### Monthly demand and average unit cost

| Product | Month | Monthly demand | Average unit cost |
| --- | --- | --- | --- |
| Asus Z10PE-D16 WS | 2016-12 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-01 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-02 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-03 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-04 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-05 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-06 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-07 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-08 | 134.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-09 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-10 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-11 | 0.00 | 704.99 |
| Crucial | 2016-12 | 210.00 | 494.47 |
| Crucial | 2017-01 | 0.00 | 494.47 |
| Crucial | 2017-02 | 0.00 | 494.47 |
| Crucial | 2017-03 | 0.00 | 494.47 |
| Crucial | 2017-04 | 0.00 | 494.47 |
| Crucial | 2017-05 | 0.00 | 494.47 |
| Crucial | 2017-06 | 0.00 | 494.47 |
| Crucial | 2017-07 | 0.00 | 494.47 |
| Crucial | 2017-08 | 0.00 | 494.47 |
| Crucial | 2017-09 | 0.00 | 494.47 |
| Crucial | 2017-10 | 0.00 | 494.47 |
| Crucial | 2017-11 | 0.00 | 494.47 |

### Discretization and product parameters

| Product | Capacity C | Initial inventory | Xmax | Δ | Average monthly demand | Maximum monthly demand |
| --- | --- | --- | --- | --- | --- | --- |
| Asus Z10PE-D16 WS | 261 | 9 | 9 | 9 | 11.17 | 134.00 |
| Crucial | 420 | 10 | 10 | 10 | 17.50 | 210.00 |

Asus Z10PE-D16 WS uses Δ=9 because Δ=10 would round the Xmax bound to zero; Crucial uses Δ=10. Capacity and Xmax are rounded down to multiples of Δ. These selected product histories are sparse: each has a single nonzero monthly demand in the chosen horizon.

### Environment, solvers, and evaluation setup

VI starts from zero, applies synchronous Bellman optimality updates over all nonterminal states/actions, keeps terminal values zero, and stops when the maximum absolute value change is below θ=10⁻³. PI starts with a feasible zero-order policy, alternates iterative policy evaluation and improvement, uses the same tolerance, and stops when the policy is stable. Both use deterministic smallest-order tie-breaking.

## Representative Iteration Outputs

The following checks were computed against the transition model, including the assignment’s expected immediate reward example.

| Case | Expected reward | Next inventory | Unmet demand |
| --- | --- | --- | --- |
| assignment example | -8,460.00 | — | — |
| shortage at zero inventory | -20,000.00 | 0.0 | 100.0 |
| remaining inventory after demand | -8,150.00 | 30.0 | 0.0 |

For the assignment example, opening inventory=50, order=80, unit cost=100, holding cost=5, shortage penalty=200, and demand outcomes 100/120/140 with probabilities 0.2/0.6/0.2 yield expected immediate reward −8,460.

### Representative Bellman iteration outputs

The tables below show a few early sweeps and the final convergence change; complete traces are represented in the convergence plots, not expanded into every sweep.

| Product | VI change after sweep 1 | Sweep 2 | Sweep 3 | Final change | Total sweeps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Asus Z10PE-D16 WS | 184,002.390 | 177,974.726 | 172,264.307 | 0.000 | 13 |
| Crucial | 202,732.700 | 10,383.870 | 10,383.870 | 0.000 | 13 |

| Product | PI evaluation change after sweep 1 | Sweep 2 | Sweep 3 | Final change | Evaluation sweeps | Improvement rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Asus Z10PE-D16 WS | 190,347.300 | 190,347.300 | 190,347.300 | 0.000 | 32 | 3 |
| Crucial | 207,677.400 | 10,383.870 | 10,383.870 | 0.000 | 15 | 2 |

## Convergence Plots

**Asus Z10PE-D16 WS — convergence**

![Asus Z10PE-D16 WS VI and PI convergence](outputs/dp/Asus%20Z10PE-D16%20WS_convergence.png)

**Asus Z10PE-D16 WS — optimal order quantity by month and opening inventory**

![Asus Z10PE-D16 WS optimal order heatmap](outputs/dp/Asus%20Z10PE-D16%20WS_order.png)

**Asus Z10PE-D16 WS — optimal state value by month and opening inventory**

![Asus Z10PE-D16 WS optimal value heatmap](outputs/dp/Asus%20Z10PE-D16%20WS_value.png)

**Crucial — convergence**

![Crucial VI and PI convergence](outputs/dp/Crucial_convergence.png)

**Crucial — optimal order quantity by month and opening inventory**

![Crucial optimal order heatmap](outputs/dp/Crucial_order.png)

**Crucial — optimal state value by month and opening inventory**

![Crucial optimal value heatmap](outputs/dp/Crucial_value.png)

## Results

Two independent finite-horizon inventory MDPs were solved for Asus Z10PE-D16 WS, Crucial. Value Iteration (VI) and Policy Iteration (PI) produced matching values and policies for both products under the tested tie rule. The model used 100 shared demand trajectories for policy comparison; the mean total costs were 134,131.40 and 191,261.00, respectively.

VI starts from zero, applies synchronous Bellman optimality updates over all nonterminal states/actions, keeps terminal values zero, and stops when the maximum absolute value change is below θ=10⁻³. PI starts with a feasible zero-order policy, alternates iterative policy evaluation and improvement, uses the same tolerance, and stops when the policy is stable. Both use deterministic smallest-order tie-breaking.

| PI improvements | Runtime (s) | Final VI change | Optimal initial-state value |
| --- | --- | --- | --- | --- | --- | --- |
| Asus Z10PE-D16 WS | VI | 13 | — | 0.0572 | 0.000000 | -134,512.09 |
| Asus Z10PE-D16 WS | PI | 32 | 3.0 | 0.0738 | — | -134,512.09 |
| Crucial | VI | 13 | — | 0.0831 | 0.000000 | -192,843.30 |
| Crucial | PI | 15 | 2.0 | 0.0529 | — | -192,843.30 |

The following table combines the metrics explicitly requested for the algorithm comparison. “Sweeps” is VI Bellman sweeps for VI and total policy-evaluation sweeps for PI. Wall-clock runtimes are from the recorded modular run and may change across machines.

| Product | Algorithm | Bellman/evaluation sweeps | PI improvement iterations | Runtime (s) | Optimal initial-state value | Mean total cost | Mean unmet demand | Fulfillment |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Asus Z10PE-D16 WS | VI | 13 | — | 0.0565 | -134,512.09 | 134,131.40 | 44.73 | 66.80% |
| Asus Z10PE-D16 WS | PI | 32 | 3.0 | 0.0721 | -134,512.09 | 134,131.40 | 44.73 | 66.80% |
| Crucial | VI | 13 | — | 0.0833 | -192,843.30 | 191,261.00 | 188.40 | 9.60% |
| Crucial | PI | 15 | 2.0 | 0.0533 | -192,843.30 | 191,261.00 | 188.40 | 9.60% |

VI and PI were tested on the exact same 100 demand trajectories for each product, using common random numbers and seed 183. Fulfillment is fulfilled units divided by total demand × 100; it would be reported as N/A if total demand were zero. Total demand is positive for both products.

| Product | Algorithm | Mean purchasing cost | Mean holding cost | Mean shortage cost | Mean total cost | Mean unmet demand | Fulfillment |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Asus Z10PE-D16 WS | VI | 57,104.19 | 13,958.80 | 63,068.41 | 134,131.40 | 44.73 | 66.80% |
| Asus Z10PE-D16 WS | PI | 57,104.19 | 13,958.80 | 63,068.41 | 134,131.40 | 44.73 | 66.80% |
| Crucial | VI | 4,944.70 | 0.00 | 186,316.30 | 191,261.00 | 188.40 | 9.60% |
| Crucial | PI | 4,944.70 | 0.00 | 186,316.30 | 191,261.00 | 188.40 | 9.60% |

The complete state tables are kept in the linked CSV artifacts. This compact sample shows the initial state, capacity boundary, selected demand-month state, and terminal-month states for each product. VI and PI agree on the displayed actions and values.

| Product | Month | Opening inventory | VI order | PI order | VI value | PI value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Asus Z10PE-D16 WS | 1 | 0 | 9 | 9 | -144,663.948 | -144,663.948 |
| Asus Z10PE-D16 WS | 1 | 9 | 9 | 9 | -134,512.092 | -134,512.092 |
| Asus Z10PE-D16 WS | 1 | 261 | 0 | 0 | -91,366.704 | -91,366.704 |
| Asus Z10PE-D16 WS | 9 | 81 | 9 | 9 | -69,794.010 | -69,794.010 |
| Asus Z10PE-D16 WS | 12 | 0 | 0 | 0 | 0.000 | 0.000 |
| Asus Z10PE-D16 WS | 12 | 261 | 0 | 0 | -9,200.120 | -9,200.120 |
| Crucial | 1 | 0 | 10 | 10 | -202,732.700 | -202,732.700 |
| Crucial | 1 | 10 | 10 | 10 | -192,843.300 | -192,843.300 |
| Crucial | 1 | 420 | 0 | 0 | -62,303.220 | -62,303.220 |
| Crucial | 12 | 0 | 0 | 0 | 0.000 | 0.000 |
| Crucial | 12 | 420 | 0 | 0 | -10,383.870 | -10,383.870 |
## Comparative Analysis

The selected demand histories are sparse, and the known monthly demand profile matters. For Asus Z10PE-D16 WS, nominal demand is 134 units in month 9 (August 2017) and zero in the preceding months; the policy orders up to Xmax=9 in earlier months to build stock because the per-month order cap prevents waiting until month 9 to accumulate enough inventory. For Crucial, nominal demand is 210 units in month 1 (December 2016), but initial inventory plus the month-1 Xmax=10 order is far below demand, so shortage is unavoidable; the policy orders zero in later zero-demand months. These explanations are for the nominal forecast; realized low/normal/high demand is stochastic.

For Asus Z10PE-D16 WS, VI was recomputed with shortage penalty 5× purchase cost. The order policy changed in 0 of 360 nonterminal states. The selected demand series is sparse, and maximum order is constrained; in this case, the larger penalty did not alter the feasible optimal orders.

![Order heatmap with five-times shortage penalty](outputs/dp/Asus%20Z10PE-D16%20WS_order_shortage5.png)

VI and PI returned the same optimal values and policies in these results. Different policies can still attain the same optimal value when actions tie in their Bellman returns. VI used fewer update sweeps for both products; observed wall-clock time varied by product, so these small runs do not imply a universal runtime advantage. A smaller Δ increases the number of inventory states and feasible actions, raising Bellman computation. Shared capacity or purchasing budgets would couple products, expand joint state/action dimensions, and intensify the curse of dimensionality. Dynamic Programming requires known transition probabilities and reward costs so it can compute Bellman expectations.

## Reproducibility

Group G=183; `random.seed(183)` and `numpy.random.seed(183)`. Product selection seed: 183. VI/PI tolerance θ=10⁻³; horizon=12 months; policy evaluation trajectories=100; shortage penalty multiplier=2, sensitivity multiplier=5. Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, Pillow 13.0.0.

- Complete implementation and generated tables/figures: [`Python notebooks consolidated/Team_183_DP.ipynb`](Python%20notebooks%20consolidated/Team_183_DP.ipynb). Modular source is in [`Modular Project/src/inventory.py`](Modular%20Project/src/inventory.py), [`Modular Project/src/dynamic_programming.py`](Modular%20Project/src/dynamic_programming.py), [`Modular Project/src/evaluation.py`](Modular%20Project/src/evaluation.py), and [`Modular Project/src/plots.py`](Modular%20Project/src/plots.py).
- Monthly product data: [`outputs/dp/selected_product_monthly.csv`](outputs/dp/selected_product_monthly.csv).
- Combined solver and trajectory metrics: [`outputs/dp/dp_comparison.csv`](outputs/dp/dp_comparison.csv).
- Full value and order arrays: [Asus VI values](outputs/dp/Asus%20Z10PE-D16%20WS_VI_values.csv), [Asus PI values](outputs/dp/Asus%20Z10PE-D16%20WS_PI_values.csv), [Asus VI policy](outputs/dp/Asus%20Z10PE-D16%20WS_VI_policy.csv), [Asus PI policy](outputs/dp/Asus%20Z10PE-D16%20WS_PI_policy.csv), [Crucial VI values](outputs/dp/Crucial_VI_values.csv), [Crucial PI values](outputs/dp/Crucial_PI_values.csv), [Crucial VI policy](outputs/dp/Crucial_VI_policy.csv), and [Crucial PI policy](outputs/dp/Crucial_PI_policy.csv).

The assignment requires two separate PDFs (MAB and DP). This Markdown report is an editable source report and does not replace those PDFs. The current assignment folder contains DOCX exports but no PDF files. Export both reports to separate PDFs before submitting. The rubric also asks for commented source code in the report; the linked notebooks and modular Python files contain the implementation, so include those source modules as code appendices in the PDF or submit them as clearly identified accompanying code files.


Local execution was used for these results. Complete the authorized Prayogshala run and attach the genuine timestamp, VM ID, and timestamped screenshots. No virtual-lab execution is claimed.
