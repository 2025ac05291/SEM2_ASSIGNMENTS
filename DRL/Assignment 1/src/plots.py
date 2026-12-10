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
