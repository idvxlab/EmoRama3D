"""Recompute Tables 4 and 5 from complete out-of-fold predictions."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from emorama3d.config import load_config
from emorama3d.evaluation import evaluate_plan

METRICS=['vad_mean_mae/valence','vad_mean_mae/arousal','vad_mean_mae/dominance',
         'vad_mean_mae/macro','vad_mean_r2/macro','emotion9_bernoulli_kl','emotion9_mae','emotion9_top3_recall']
NAMES={'prior':'Train Prior','siglip':'SigLIP2 frozen','qwen3_vl_frozen':'Qwen3-VL frozen',
       'qwen3_vl':'Qwen3-VL QLoRA','qwen3_vl_zero_shot':'Qwen3-VL zero-shot'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/base.yaml');p.add_argument('--output',default='results')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--include-yaw',action='store_true')
    mode.add_argument('--yaw-only',action='store_true')
    a=p.parse_args();c=load_config(a.config);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    suites=['yaw'] if a.yaw_only else ['main','input','zero_shot']+(['yaw'] if a.include_yaw else [])
    for suite in suites:
        result,_=evaluate_plan(c,Path(c['paths']['runs_dir'])/'plans'/f'{suite}.json',out/suite,metric_keys=METRICS)
        rows+=result
    text=build_tables(rows,not a.yaw_only,a.include_yaw or a.yaw_only)
    filename='augmentation.md' if a.yaw_only else 'metrics.md'
    (out/filename).write_text(text,encoding='utf-8')
    print(text)
    print(f'Results saved to {out}')

def build_tables(rows,include_main=True,include_yaw=False):
    lookup={(r['group'],r['model'],r['metric']):r for r in rows}
    def value(group,model,metric):
        r=lookup[(group,model,metric)]
        if r['mean'] is None:return 'N/A'
        return f"{r['mean']:.3f}"+(f" ± {r['std']:.3f}" if r['std'] is not None else '')
    text=[]
    if include_main:
        text=['# Table 4: main evaluation','',
          '| Input | Model | V MAE | A MAE | D MAE | VAD MAE | VAD R2 | Emotion KL | Emotion MAE | Top-3 Recall |',
          '|---|---|'+'---:|'*8]
    specs=[('Prior','main','prior')]+[('Cubemap','main',m) for m in ['siglip','qwen3_vl_frozen','qwen3_vl']]
    specs+=[('Cubemap','zero_shot','qwen3_vl_zero_shot')]+[('ERP','input_equirectangular',m) for m in ['siglip','qwen3_vl']]
    if include_main:
        for kind,group,model in specs:text.append('| '+ ' | '.join([kind,NAMES[model]]+[value(group,model,m) for m in METRICS])+' |')
    if include_yaw:
        text+=['','# Table 5: fixed-epoch ERP augmentation','',
               '| Model | Setting | VAD MAE | Emotion MAE | Top-3 Recall |','|---|---|---:|---:|---:|']
        for model in ['siglip','qwen3_vl']:
            for aug in ['original','repeat10','yaw10']:
                text.append('| '+' | '.join([NAMES[model],aug]+[value('yaw_'+aug,model,m) for m in ['vad_mean_mae/macro','emotion9_mae','emotion9_top3_recall']])+' |')
    return '\n'.join(text).lstrip()+'\n'

if __name__=='__main__':main()
