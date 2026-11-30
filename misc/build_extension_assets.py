"""Generate paper and slide assets from the frozen extension CSVs; no inference."""
from pathlib import Path
import csv, json, shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def rows(path):
 with (ROOT/path).open() as f:return list(csv.DictReader(f))
def tex_table(name,headers,data,cols):
 lines=[r'\begin{tabular}{'+cols+'}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
 lines += [' & '.join(map(str,r))+r' \\' for r in data]
 lines += [r'\bottomrule',r'\end{tabular}']
 (ROOT/'report/tables'/name).write_text('\n'.join(lines)+'\n')
def main():
 acc=rows('results/vit/accuracy_full/accuracy.csv')
 tex_table('vit_accuracy.tex',['Patch tokens','Bytes','Accuracy (\\%)','Drop (pp)'],[(r['case'],f"{int(r['tensor_bytes']):,}",f"{float(r['accuracy_pct']):.2f}",r['drop_vs_196_pts'] or '--') for r in acc if r['case']!='full_fp32'],'lrrr')
 privacy={e:rows(f'results/vit/privacy_epochs_{e}/metrics.csv') for e in [20,60,120]}
 def metric(e,k):return next(r for r in privacy[e] if r['split']=='test' and r['keep']==str(k) and r['attacker']=='decoder')
 training=json.loads((ROOT/'results/vit/privacy_epochs_120/training.json').read_text())
 tex_table('vit_privacy.tex',['Tokens','SSIM 20','SSIM 60','SSIM 120','PSNR 120','Epoch'],[(k,*[f"{float(metric(e,k)['ssim']):.4f}" for e in [20,60,120]],f"{float(metric(120,k)['psnr_db']):.2f}",training[str(k)]['best_epoch']) for k in [196,147,98]],'lrrrrr')
 policy=rows('results/netem/policy_t4/summary.csv')
 labels={'fixed-49':'Fixed 49','fixed-98':'Fixed 98','fixed-147':'Fixed 147','fixed-196':'Fixed 196','bandwidth-100ms':'Bandwidth','escalate-100ms-t0.835':'Escalation'}
 tex_table('policy.tex',['Trace','Policy','Images','Accuracy (\\%)','Miss (\\%)','Time miss (\\%)','Mean kB'],[(r['trace'].replace('_test','').upper(),labels[r['policy']],r['images'],r['accuracy_pct'],r['miss_pct'],r['time_miss_pct_secondary'],r['mean_kb']) for r in policy],'llrrrrr')
 static=rows('results/netem/static_t4/summary.csv')
 tex_table('static_hardware.tex',['Model','Case','CPU cloud p50','T4 estimate p50'],[(model.upper(),case.replace('-',' '),r['cpu_cloud_p50_ms'],r['t4_cloud_p50_ms']) for model in ['vgg','vit'] for case in (['raw','pool5-fp16','local'] if model=='vgg' else ['raw','49','local']) for r in static if r['profile']=='bandwidth_limited' and r['model']==model and r['case']==case],'llrr')
 fig,axes=plt.subplots(1,2,figsize=(10,3.4))
 for e,color in zip([20,60,120],['#005e77','#718248','#b06737']):
  axes[0].plot([196,147,98],[float(metric(e,k)['ssim']) for k in [196,147,98]],'o-',label=f'{e} epochs',color=color)
 for k,color in zip([196,147,98],['#005e77','#718248','#b06737']):
  h=training[str(k)]['history'];axes[1].plot([x['epoch'] for x in h],[x['tuning_mse'] for x in h],label=f'{k} tokens',color=color)
 axes[0].set(xlabel='Retained patch tokens (+ CLS)',ylabel='TEST reconstruction SSIM',ylim=(0,1));axes[0].set_xticks([98,147,196]);axes[0].invert_xaxis()
 axes[1].set(xlabel='Epoch',ylabel='Tuning MSE')
 for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.tight_layout();fig.savefig(ROOT/'report/figures/vit_training.png',dpi=210);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(10,3.6))
 for ax,trace in zip(axes,['step_test','lte_test']):
  for r in policy:
   if r['trace']!=trace:continue
   fixed=r['policy'].startswith('fixed');color='#718096' if fixed else ('#005e77' if r['policy']=='bandwidth-100ms' else '#b06737')
   ax.scatter(float(r['miss_pct']),float(r['accuracy_pct']),color=color,s=40)
   ax.annotate(labels[r['policy']],(float(r['miss_pct']),float(r['accuracy_pct'])),xytext=((-28,-16) if r['policy']=='escalate-100ms-t0.835' and trace=='step_test' else (5,12) if r['policy']=='fixed-147' else (4,-12) if r['policy']=='fixed-98' else (4,5)),textcoords='offset points',fontsize=8)
  ax.set(title=trace.replace('_test','').upper(),xlabel='Requests exceeding 100 ms (%)',ylabel='Accuracy on processed images (%)',xlim=(-2,115),ylim=(80,89));ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(ROOT/'report/figures/policy_tradeoff.png',dpi=210);plt.close(fig)
 shutil.copy2(ROOT/'results/vit/privacy_epochs_120/test_examples.png',ROOT/'report/figures/vit_reconstruction_examples.png')
 for n in ['vit_training.png','policy_tradeoff.png','vit_reconstruction_examples.png']:shutil.copy2(ROOT/'report/figures'/n,ROOT/'slides/figures'/n)
 print('Generated extension tables and figures from frozen CSVs.')
if __name__=='__main__':main()
