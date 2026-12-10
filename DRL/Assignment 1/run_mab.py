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
