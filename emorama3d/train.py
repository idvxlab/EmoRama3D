"""Train or evaluate one model, fold, and seed."""
import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from .paths import portable_path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .config import load_config, validate_config, save_resolved_config
from .constants import DEFAULT_TRAINING_SEEDS, PROTOCOL_VERSION, PREDICTION_SCHEMA_VERSION, SUPERVISION_WEIGHTS
from .data import BenchmarkDataset, extract_targets, load_distributions
from .losses import affect_loss, stack_targets
from .metrics import compute_metrics, selection_score, validate_prediction
from .models import build_model, probabilities_from_logits, QwenZeroShotPredictor
from .prepare import require_preflight
from .splits import load_split_manifest, records_for_fold, validate_split_manifest
from .provenance import digest, write_json, data_identity

MODEL_CHOICES=('prior','siglip','qwen3_vl_frozen','qwen3_vl','qwen3_vl_zero_shot')


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False


def collate(batch): return batch


def write_jsonl(path,rows):
    path=portable_path(path); temporary=path.with_suffix('.jsonl.tmp')
    with temporary.open('w',encoding='utf-8',newline='\n') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    temporary.replace(path)


def prediction_row(record,prediction,metadata):
    validate_prediction(prediction)
    return {'sample_id':record['sample_id'],'scene_id':record['scene_id'],
            'schema_version':PREDICTION_SCHEMA_VERSION,**metadata,'prediction':prediction}


def prior_prediction(records):
    targets=[extract_targets(r) for r in records]
    return {k:np.mean([t[k] for t in targets],axis=0).tolist() for k in targets[0]}


def predict_model(model,loader,metadata):
    model.eval(); result=[]
    with torch.inference_mode():
        for items in loader:
            outputs=probabilities_from_logits(model(items))
            for i,item in enumerate(items):
                pred={k:v[i].float().cpu().tolist() for k,v in outputs.items()}
                result.append(prediction_row(item.record,pred,metadata))
    return result


def score_rows(rows,records):
    by_id={r['sample_id']:r for r in records}
    return compute_metrics([r['prediction'] for r in rows],[by_id[r['sample_id']] for r in rows])


def budget(config,model,n):
    t=config['training']; batch=t['batch_size']; accum=t['effective_batch_size']//batch
    multiple=10 if t['augmentation'] in ('repeat10','yaw10') else 1
    items=n*multiple; batches=math.ceil(items/batch)
    epochs=t['siglip_max_epochs'] if model=='siglip' else t['max_epochs']
    steps=math.ceil(batches/accum)
    return {'train_unique_samples':n,'train_items_per_epoch':items,'microbatch_size':batch,
            'effective_batch_size':t['effective_batch_size'],'batches_per_epoch':batches,
            'optimizer_steps_per_epoch':steps,'max_epochs':epochs,
            'planned_optimizer_steps':steps*epochs,'fixed_epochs':t['fixed_epochs']}


def trainable_state(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}


def verify_trainable(model,name,config):
    names=[n for n,p in model.named_parameters() if p.requires_grad]
    if not names or not any(n.startswith('head.') for n in names):
        raise ValueError('No task head is trainable')
    outside=[n for n in names if not n.startswith('head.')]
    if name in ('siglip','qwen3_vl_frozen') and outside:
        raise ValueError('Frozen backbone contains trainable parameters')
    if name=='qwen3_vl':
        import re
        layers=model.backbone.config.text_config.num_hidden_layers
        minimum=layers-config['models']['qwen']['top_language_layers']
        if not outside: raise ValueError('No trainable LoRA parameters')
        for n in outside:
            match=re.search(r'\.layers\.(\d+)\.',n)
            if 'lora_' not in n or any(x in n.lower() for x in ('visual','vision_tower','projector','merger')) or not match or int(match.group(1))<minimum:
                raise ValueError(f'Unexpected trainable parameter: {n}')
    return names


def build_optimizer(model,name,c):
    t=c['training']; head=[]; adapters=[]
    for n,p in model.named_parameters():
        if p.requires_grad: (head if n.startswith('head.') else adapters).append(p)
    groups=[{'params':head,'lr':t['siglip_lr'] if name=='siglip' else t['head_lr']}]
    if adapters: groups.append({'params':adapters,'lr':t['adapter_lr']})
    return torch.optim.AdamW(groups,weight_decay=t['siglip_weight_decay'] if name=='siglip' else t['weight_decay'])


def train_one_run(name,split,c,metadata,seed,out,smoke=False,model_factory=build_model):
    t=c['training']; b=budget(c,name,len(split['train']))
    train=BenchmarkDataset(split['train'],c['paths']['dataset_root'],t['input_kind'],t['augmentation'],t['loss_weights']['dist']>0,c['paths'].get('yaw_dir'))
    evaluation={key:BenchmarkDataset(split[key][:2] if smoke else split[key],c['paths']['dataset_root'],t['input_kind'])
                for key in ('validation','test')}
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(train,batch_size=t['batch_size'],shuffle=True,generator=generator,
                      num_workers=t['num_workers'],collate_fn=collate)
    loaders={k:DataLoader(ds,batch_size=t['batch_size'],collate_fn=collate) for k,ds in evaluation.items()}
    model=model_factory(name,c)
    if torch.cuda.is_available() and not any(p.is_cuda for p in model.parameters()): model=model.cuda()
    trainable=verify_trainable(model,name,c)
    write_json(out/'trainable_parameters.json',{'names':trainable,
        'count':sum(p.numel() for p in model.parameters() if p.requires_grad)})
    device=next(model.head.parameters()).device
    optimizer=build_optimizer(model,name,c)
    accumulation=t['effective_batch_size']//t['batch_size']
    epochs=1 if smoke else b['max_epochs']
    batch_limit=min(len(loader),2*accumulation) if smoke else len(loader)
    total_steps=epochs*math.ceil(batch_limit/accumulation)
    warmup=round(total_steps*t['warmup_fraction'])
    def schedule(step):
        if step<warmup: return (step+1)/max(1,warmup)
        return max(0.,(total_steps-step)/max(1,total_steps-warmup))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    history=[]; best=float('inf'); best_epoch=None; stale=0; steps=0; state=None
    patience=t['siglip_patience'] if name=='siglip' else t['patience']
    for epoch in range(1,epochs+1):
        started=time.perf_counter(); model.train()
        if name in ('siglip','qwen3_vl_frozen'): model.backbone.eval()
        optimizer.zero_grad(set_to_none=True); logs=[]; item_count=0; input_stats=[]
        for index,items in enumerate(loader):
            if index>=batch_limit: break
            outputs=model(items)
            loss,parts=affect_loss(outputs,stack_targets(items,device),t['loss_weights'])
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            start=(index//accumulation)*accumulation
            end=min(start+accumulation,batch_limit)
            # Sample weighting also handles the final short microbatch exactly.
            window_items=min(end*t['batch_size'],len(train))-start*t['batch_size']
            (loss*len(items)/window_items).backward()
            logs.append((len(items),parts)); item_count+=len(items)
            input_stats.append(getattr(model,'last_input_stats',{}))
            if index+1==end:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],t['gradient_clip'],error_if_nonfinite=True)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True); steps+=1
        val_rows=predict_model(model,loaders['validation'],metadata)
        if not smoke and item_count!=b['train_items_per_epoch']:
            raise AssertionError('Incomplete epoch: training item count differs')
        metrics=score_rows(val_rows,split['validation']); score=selection_score(metrics)
        entry={'epoch':epoch,'train_items':item_count,'optimizer_steps_cumulative':steps,
               'loss_components':{k:sum(n*p[k] for n,p in logs)/item_count for k in logs[0][1]},
               'validation_score':score,'validation_metrics':metrics,
               'elapsed_seconds':time.perf_counter()-started,'input_stats':input_stats,
               'learning_rates':scheduler.get_last_lr()}
        history.append(entry); write_json(out/'history.json',history)
        print(json.dumps({k:v for k,v in entry.items() if k!='input_stats'}),flush=True)
        if score<best-1e-10:
            best=score; best_epoch=epoch; state=trainable_state(model); stale=0
            torch.save(state,out/'checkpoint.pt')
            write_jsonl(out/'validation_predictions.jsonl',val_rows)
        else: stale+=1
        if not smoke and not t['fixed_epochs'] and stale>=patience: break
    if state is None: raise RuntimeError('No valid checkpoint')
    if not smoke and t['fixed_epochs'] and steps!=b['planned_optimizer_steps']:
        raise AssertionError('Fixed training budget not completed')
    missing,unexpected=model.load_state_dict(state,strict=False)
    if unexpected or set(trainable)-set(state): raise ValueError('Incomplete trainable checkpoint')
    test_rows=predict_model(model,loaders['test'],metadata)
    summary={**b,'actual_optimizer_steps':steps,'epochs_completed':len(history),'best_epoch':best_epoch,
             'best_validation_score':best,'smoke':smoke,'device':str(device)}
    return test_rows,summary


def config_identity(c,name,preflight,smoke):
    identity={'protocol':PROTOCOL_VERSION,'model':name,'training':c['training'],
              'models':copy.deepcopy(c['models']),'smoke':smoke,**data_identity(c),
              'image_fingerprint':preflight.get('image_fingerprint')}
    # Model paths are relocatable; retain IDs, never machine-specific project roots.
    root=portable_path(c['project_root']).resolve()
    for model in identity['models'].values():
        path=portable_path(model['model_id'])
        if path.is_absolute():
            try: model['model_id']='<PROJECT_ROOT>/'+path.relative_to(root).as_posix()
            except ValueError: pass
    return digest(identity),identity


def apply_training_args(c,args):
    """Apply an explicit arm; reject any coefficient outside its fixed definition."""
    t=c['training']
    if args.supervision is not None:
        t['supervision']=args.supervision
        t['loss_weights'].update(SUPERVISION_WEIGHTS[args.supervision])
    elif args.model=='qwen3_vl_zero_shot':
        t['supervision']='baseline'
        t['loss_weights'].update(SUPERVISION_WEIGHTS['baseline'])
    for attr in ('input_kind','augmentation'):
        if getattr(args,attr) is not None: t[attr]=getattr(args,attr)
    if args.fixed_epochs is not None: t['fixed_epochs']=args.fixed_epochs
    for key in ('variance','dist','top3'):
        if getattr(args,'lambda_'+key) is not None: t['loss_weights'][key]=getattr(args,'lambda_'+key)
    validate_config(c)


def run(args):
    c=load_config(args.config,args.project_root)
    if args.runs_dir: c['paths']['runs_dir']=str(portable_path(args.runs_dir).resolve())
    apply_training_args(c,args)
    t=c['training']
    zero=args.model=='qwen3_vl_zero_shot'
    if zero and (args.fold is not None or args.seed is not None or t['input_kind']!='cubemap' or t['augmentation']!='original'):
        raise ValueError('Zero-shot is one full-dataset cubemap inference; omit fold and seed')
    if not zero and (args.fold not in range(5) if args.fold is not None else True):
        raise ValueError('Select fold 0..4')
    if not zero and args.seed not in DEFAULT_TRAINING_SEEDS: raise ValueError('Invalid training seed')
    if zero and t['supervision']!='baseline':
        raise ValueError('Zero-shot uses no auxiliary training supervision')
    preflight=require_preflight(c,images=args.model!='prior')
    records=load_distributions(c['paths']['distributions'])
    manifest=load_split_manifest(c['paths']['split_manifest']); validate_split_manifest(manifest,records)
    fingerprint,identity=config_identity(c,args.model,preflight,args.smoke)
    root=portable_path(c['paths']['runs_dir'])/('smoke' if args.smoke else 'formal')/args.model/f'config_{fingerprint[:16]}'
    out=root/'all_samples' if zero else root/f'seed_{args.seed}'/f'fold_{args.fold}'
    metadata={**data_identity(c),'protocol':PROTOCOL_VERSION,'model':args.model,'seed':args.seed,'fold':args.fold,
              'config_fingerprint':fingerprint,'image_fingerprint':preflight.get('image_fingerprint')}
    metadata['run_id']=digest(metadata)
    if out.exists():
        previous=json.loads((out/'run_manifest.json').read_text()) if (out/'run_manifest.json').exists() else {}
        if previous.get('status')=='complete' and previous.get('run_id')==metadata['run_id']:
            print(f'Already complete: {out}'); return out
        raise FileExistsError(f'Incomplete/colliding run preserved: {out}. Archive it explicitly before retrying.')
    out.mkdir(parents=True,exist_ok=False)
    split=records_for_fold(records,manifest,args.fold) if not zero else {'train':[],'validation':[],'test':records}
    run_manifest={**metadata,'status':'running','smoke':args.smoke,'identity':identity,
                  'input_kind':t['input_kind'],'augmentation':t['augmentation'],'loss_weights':t['loss_weights'],
                  'supervision':t['supervision'],'loss_applied':args.model not in ('prior','qwen3_vl_zero_shot'),
                  'split_sample_ids':{k:[r['sample_id'] for r in v] for k,v in split.items()},
                  'split_scene_ids':{k:sorted({r['scene_id'] for r in v}) for k,v in split.items()},
                  'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
                  'torch_version':torch.__version__}
    write_json(out/'run_manifest.json',run_manifest); save_resolved_config(c,out/'config.resolved.json')
    print(json.dumps({'supervision':t['supervision'],'loss_weights':t['loss_weights'],
                      'loss_applied':run_manifest['loss_applied']}),flush=True)
    try:
        set_seed(args.seed if args.seed is not None else 42)
        if args.model=='prior':
            pred=prior_prediction(split['train'])
            rows=[prediction_row(r,pred,metadata) for r in split['test']]
            validation=[prediction_row(r,pred,metadata) for r in split['validation']]
            write_jsonl(out/'validation_predictions.jsonl',validation)
            summary={'actual_optimizer_steps':0,'best_validation_score':selection_score(score_rows(validation,split['validation']))}
        elif zero:
            predictor=QwenZeroShotPredictor(c['models']['qwen'])
            dataset=BenchmarkDataset(records[:2] if args.smoke else records,c['paths']['dataset_root'])
            rows=[]; failures=[]
            write_json(out/'prompt.json',{'prompt':predictor.PROMPT,'sha256':digest(predictor.PROMPT),
                                         'temperature':0,'do_sample':False})
            for i in range(len(dataset)):
                item=dataset[i]
                try:
                    pred,raw=predictor.predict(item)
                    row=prediction_row(item.record,pred,metadata); row['raw_response']=raw; rows.append(row)
                except (ValueError,KeyError,TypeError) as exc:
                    failures.append({'sample_id':item.record['sample_id'],'error':str(exc),
                                     'raw_response':getattr(predictor,'last_raw_response',None)})
                write_jsonl(out/'predictions.jsonl',rows); write_jsonl(out/'failures.jsonl',failures)
            if failures: raise ValueError(f'{len(failures)} zero-shot parse failures; no imputation')
            summary={'actual_optimizer_steps':0,'device':str(next(predictor.model.parameters()).device)}
        else:
            rows,summary=train_one_run(args.model,split,c,metadata,args.seed,out,args.smoke)
        write_jsonl(out/'predictions.jsonl',rows)
        write_json(out/'metrics.json',score_rows(rows,split['test']))
        run_manifest.update(status='complete',training_budget=summary)
        write_json(out/'run_manifest.json',run_manifest)
    except BaseException as exc:
        run_manifest.update(status='failed',error=repr(exc)); write_json(out/'run_manifest.json',run_manifest)
        raise
    print(f'Completed: {out}',flush=True)
    return out


def build_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/base.yaml'); p.add_argument('--project-root'); p.add_argument('--runs-dir')
    p.add_argument('--model',choices=MODEL_CHOICES,required=True)
    p.add_argument('--supervision',choices=tuple(SUPERVISION_WEIGHTS))
    p.add_argument('--seed',type=int,choices=DEFAULT_TRAINING_SEEDS); p.add_argument('--fold',type=int,choices=range(5))
    p.add_argument('--input-kind',choices=('cubemap','equirectangular'))
    p.add_argument('--augmentation',choices=('original','repeat10','yaw10'))
    p.add_argument('--fixed-epochs',action=argparse.BooleanOptionalAction,default=None); p.add_argument('--smoke',action='store_true')
    for k in ('variance','dist','top3'): p.add_argument('--lambda-'+k,type=float)
    return p


if __name__=='__main__': run(build_parser().parse_args())
