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
