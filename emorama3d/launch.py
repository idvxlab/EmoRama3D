"""Independent single-GPU workers; fixed supervision protocol across all folds and seeds."""
import argparse
import copy
import json
import os
import queue
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .paths import portable_path
from .config import load_config, validate_config
from .constants import DEFAULT_TRAINING_SEEDS, SUPERVISION_WEIGHTS
from .prepare import require_preflight, require_yaw
from .provenance import write_json, data_identity
from .train import config_identity

BACKBONES=('siglip','qwen3_vl')
STAGES=('supervision','main','input','yaw','zero_shot')


def job(c,preflight,group,model,seed,fold,supervision='full',input_kind='cubemap',augmentation='original',fixed=False,smoke=False):
    cfg=copy.deepcopy(c); t=cfg['training']
    weights=SUPERVISION_WEIGHTS[supervision]
    t.update(supervision=supervision,input_kind=input_kind,augmentation=augmentation,fixed_epochs=fixed)
    t['loss_weights'].update(weights)
    validate_config(cfg)
    fingerprint,_=config_identity(cfg,model,preflight,smoke)
    path=portable_path(c['paths']['runs_dir'])/('smoke' if smoke else 'formal')/model/f'config_{fingerprint[:16]}'
    path=path/'all_samples' if model=='qwen3_vl_zero_shot' else path/f'seed_{seed}'/f'fold_{fold}'
    args=['--model',model,'--supervision',supervision,'--input-kind',input_kind,'--augmentation',augmentation]
    for key,value in weights.items(): args += ['--lambda-'+key,str(value)]
    if seed is not None: args+=['--seed',str(seed),'--fold',str(fold)]
    args+=['--fixed-epochs' if fixed else '--no-fixed-epochs']
    if smoke: args+=['--smoke']
    return {'group':group,'model':model,'seed':seed,'fold':fold,'arguments':args,
            **weights,'supervision':supervision,'input_kind':input_kind,
            'augmentation':augmentation,'fixed_epochs':fixed,'config_fingerprint':fingerprint,'run_dir':path.as_posix()}


def make_plan(c,stage,preflight):
    if stage not in ('smoke',*STAGES): raise ValueError(f'Unknown suite: {stage}')
    jobs=[]
    if stage=='smoke':
        for model,kind in [('siglip','cubemap'),('qwen3_vl_frozen','cubemap'),('qwen3_vl','cubemap'),('siglip','equirectangular'),('qwen3_vl','equirectangular')]:
            jobs.append(job(c,preflight,'smoke',model,42,0,input_kind=kind,smoke=True))
    elif stage=='zero_shot':
        jobs.append(job(c,preflight,'zero_shot','qwen3_vl_zero_shot',None,None,supervision='baseline'))
    else:
        if stage=='supervision':
            specs=[(arm,m,arm,'cubemap','original',False) for arm in SUPERVISION_WEIGHTS for m in BACKBONES]
        elif stage=='main':
            specs=[('main',m,'full','cubemap','original',False) for m in ('prior',*BACKBONES,'qwen3_vl_frozen')]
        elif stage=='input':
            specs=[(f'input_{kind}',m,'full',kind,'original',False) for kind in ('cubemap','equirectangular') for m in BACKBONES]
        elif stage=='yaw':
            specs=[(f'yaw_{aug}',m,'full','equirectangular',aug,True) for aug in ('original','repeat10','yaw10') for m in BACKBONES]
        for fold in range(5):
            for group,model,arm,kind,aug,fixed in specs:
                for seed in DEFAULT_TRAINING_SEEDS:
                    jobs.append(job(c,preflight,group,model,seed,fold,arm,kind,aug,fixed))
    return {'stage':stage,**data_identity(c),'groups':sorted({j['group'] for j in jobs}),'jobs':jobs}


def completed(j,smoke=False):
    p=portable_path(j['run_dir'])/'run_manifest.json'
    if not p.exists(): return False
    m=json.loads(p.read_text(encoding='utf-8'))
    return m.get('status')=='complete' and m.get('smoke')==smoke and m.get('config_fingerprint')==j['config_fingerprint']


def require_gpu_smokes(c,preflight):
    for j in make_plan(c,'smoke',preflight)['jobs']:
        if not completed(j,True): raise ValueError('Run --suite smoke successfully before formal GPU jobs')
        m=json.loads((portable_path(j['run_dir'])/'run_manifest.json').read_text(encoding='utf-8'))
        if not m['training_budget']['device'].startswith('cuda'):
            raise ValueError('CPU/synthetic smoke cannot authorize formal GPU experiments')


def execute(c,args,plan):
    if args.dry_run:
        print(f"{plan['stage']}: {len(plan['jobs'])} planned jobs")
        return
    pending=queue.Queue()
    stop=threading.Event()
    for j in plan['jobs']:
        if not completed(j,plan['stage']=='smoke'): pending.put(j)
    logdir=portable_path(c['paths']['runs_dir'])/'logs'/plan['stage']; logdir.mkdir(parents=True,exist_ok=True)
    def worker(gpu):
        while not stop.is_set():
            try: j=pending.get_nowait()
            except queue.Empty: return
            command=[sys.executable,'-m','emorama3d.train','--config',str(portable_path(args.config).resolve()),
                     '--project-root',c['project_root'],'--runs-dir',c['paths']['runs_dir'],*j['arguments']]
            env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=gpu
            env['TOKENIZERS_PARALLELISM']='false'; env.setdefault('OMP_NUM_THREADS','4')
            name=f"{j['group']}_{j['model']}_s{j['seed']}_f{j['fold']}_{j['config_fingerprint'][:8]}.log"
            print(f"GPU {gpu}: {name}",flush=True)
            with (logdir/name).open('w',encoding='utf-8') as f:
                try:
                    subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
                except BaseException:
                    stop.set()
                    raise
            pending.task_done()
    gpus=args.gpus.split(',')
    if len(set(gpus))!=len(gpus) or any(not x.isdigit() for x in gpus): raise ValueError('Unique integer GPU IDs required')
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        results=[pool.submit(worker,gpu) for gpu in gpus]
        for result in results: result.result()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/base.yaml'); p.add_argument('--project-root'); p.add_argument('--runs-dir')
    p.add_argument('--suite',choices=('all','smoke',*STAGES),required=True)
    p.add_argument('--gpus',default='0,1,2,3'); p.add_argument('--dry-run',action='store_true')
    a=p.parse_args(); c=load_config(a.config,a.project_root)
    if a.runs_dir: c['paths']['runs_dir']=str(portable_path(a.runs_dir).resolve())
    preflight=require_preflight(c)
    if not a.dry_run and a.suite in ('yaw','all'): require_yaw(c)
    if not a.dry_run and a.suite!='smoke': require_gpu_smokes(c,preflight)
    for stage in STAGES if a.suite=='all' else (a.suite,):
        plan=make_plan(c,stage,preflight)
        path=portable_path(c['paths']['runs_dir'])/'plans'/f'{stage}.json'
        if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=plan:
            raise ValueError(f'Existing plan differs; use a new Benchmark output root: {path}')
        write_json(path,plan); execute(c,a,plan)
    if a.suite=='all':
        plans=[json.loads((portable_path(c['paths']['runs_dir'])/'plans'/f'{s}.json').read_text(encoding='utf-8')) for s in STAGES]
        combined={**data_identity(c),'groups':[g for p in plans for g in p['groups']],
                  'jobs':[j for p in plans for j in p['jobs']]}
        write_json(portable_path(c['paths']['runs_dir'])/'plans'/'paper.json',combined)


if __name__=='__main__': main()
