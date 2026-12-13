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
