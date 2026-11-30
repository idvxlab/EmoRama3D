"""Strict run validation, full OOF metrics per seed, then three-seed mean/std."""
import json
from pathlib import Path
from .paths import portable_path
import numpy as np
from .constants import DEFAULT_TRAINING_SEEDS, PROTOCOL_VERSION
from .data import load_distributions, read_jsonl
from .metrics import validate_prediction, compute_metrics, flatten
from .splits import load_split_manifest, validate_split_manifest
from .provenance import data_identity, write_json


def read_run(path,c,folds,part='test',expected_model=None,expected_seed=None,expected_fold=None):
    path=portable_path(path)
    m=json.loads((path/'run_manifest.json').read_text(encoding='utf-8'))
    if m['status']!='complete' or m['smoke'] or m['protocol']!=PROTOCOL_VERSION:
        raise ValueError(f'Incomplete, smoke or old protocol run: {path}')
    for k,v in data_identity(c).items():
        if m.get(k)!=v: raise ValueError(f'{k} mismatch: {path}')
    for key,value in [('model',expected_model),('seed',expected_seed),('fold',expected_fold)]:
        if value is not None and m[key]!=value: raise ValueError(f'{key} mismatch: {path}')
    zero=m['model']=='qwen3_vl_zero_shot'
    if zero:
        expected=set().union(*(set(f['test_sample_ids']) for f in folds['folds']))
        if m['fold'] is not None or m['seed'] is not None or part!='test': raise ValueError('Invalid zero-shot identity')
    else:
        f=next(f for f in folds['folds'] if f['fold']==m['fold'])
        expected=set(f[f'{part}_sample_ids'])
        for p in ('train','validation','test'):
            if set(m['split_sample_ids'][p])!=set(f[f'{p}_sample_ids']) or set(m['split_scene_ids'][p])!=set(f[f'{p}_scene_ids']):
                raise ValueError('Run split membership differs from frozen manifest')
    filename='predictions.jsonl' if part=='test' else 'validation_predictions.jsonl'
    rows=[r for _,r in read_jsonl(path/filename)]
    ids=[r['sample_id'] for r in rows]
    if set(ids)!=expected or len(ids)!=len(expected): raise ValueError('Incomplete or duplicated prediction samples')
    for r in rows:
        for key in ('model','seed','fold','run_id','config_fingerprint','dataset_fingerprint','annotations_fingerprint','split_fingerprint','code_fingerprint','image_fingerprint','protocol'):
            if r.get(key)!=m.get(key): raise ValueError(f'Prediction {key} mismatch')
        validate_prediction(r['prediction'])
    return rows,m


def validate_yaw_budgets(plan):
    repeat={(j['model'],j['seed'],j['fold']):j for j in plan['jobs'] if j['group']=='yaw_repeat10'}
    yaw={(j['model'],j['seed'],j['fold']):j for j in plan['jobs'] if j['group']=='yaw_yaw10'}
    if not repeat and not yaw: return
    if set(repeat)!=set(yaw): raise ValueError('Repeat/Yaw runs must form matched pairs')
    for key,j in repeat.items():
        manifests=[json.loads((portable_path(x['run_dir'])/'run_manifest.json').read_text(encoding='utf-8')) for x in (j,yaw[key])]
        budgets=[m['training_budget'] for m in manifests]
        for field in ('train_unique_samples','train_items_per_epoch','microbatch_size','effective_batch_size',
                      'optimizer_steps_per_epoch','max_epochs','planned_optimizer_steps',
                      'actual_optimizer_steps','epochs_completed','fixed_epochs'):
            if budgets[0][field]!=budgets[1][field]: raise ValueError(f'Repeat/Yaw budget mismatch: {field}')
        for m in manifests:
            b=m['training_budget']
            if not b['fixed_epochs'] or b['actual_optimizer_steps']!=b['planned_optimizer_steps']:
                raise ValueError('Incomplete fixed-epoch Yaw experiment')
        configs=[json.loads((portable_path(x['run_dir'])/'config.resolved.json').read_text(encoding='utf-8'))['training'] for x in (j,yaw[key])]
        for t in configs: t.pop('augmentation')
        if configs[0]!=configs[1]: raise ValueError('Repeat/Yaw optimization settings differ')


def evaluate_plan(c,plan_path,output,metric_keys=None):
    plan=json.loads(portable_path(plan_path).read_text(encoding='utf-8'))
    for k,v in data_identity(c).items():
        if plan.get(k)!=v: raise ValueError(f'Plan identity changed: {k}')
    validate_yaw_budgets(plan)
    records=load_distributions(c['paths']['distributions']); truth={r['sample_id']:r for r in records}
    folds=load_split_manifest(c['paths']['split_manifest']); validate_split_manifest(folds,records)
    seed_rows=[]; summaries=[]
    for group in plan['groups']:
        jobs=[j for j in plan['jobs'] if j['group']==group]
        models=sorted({j['model'] for j in jobs})
        for model in models:
            zero=model=='qwen3_vl_zero_shot'
            seeds=[None] if zero else list(DEFAULT_TRAINING_SEEDS)
            all_scores=[]
            for seed in seeds:
                chosen=[j for j in jobs if j['model']==model and j['seed']==seed]
                if len(chosen)!=(1 if zero else 5): raise ValueError('Expected all five folds for each seed')
                predictions={}
                for j in chosen:
                    rows,m=read_run(j['run_dir'],c,folds,expected_model=model,expected_seed=seed,expected_fold=j['fold'])
                    if m['config_fingerprint']!=j['config_fingerprint']: raise ValueError('Plan config mismatch')
                    for r in rows:
                        if r['sample_id'] in predictions: raise ValueError('Duplicate OOF sample')
                        if r['scene_id']!=truth[r['sample_id']]['scene_id']: raise ValueError('Prediction scene mismatch')
                        predictions[r['sample_id']]=r['prediction']
                if set(predictions)!=set(truth): raise ValueError('OOF coverage incomplete')
                ids=sorted(truth)
                scores=flatten(compute_metrics([predictions[s] for s in ids],[truth[s] for s in ids]))
                if metric_keys is not None:
                    scores={key:scores[key] for key in metric_keys}
                all_scores.append(scores)
                for metric,value in scores.items():
                    seed_rows.append({'group':group,'model':model,'seed':seed,'n':len(ids),'metric':metric,'value':value})
            for metric in all_scores[0]:
                values=[s[metric] for s in all_scores]
                valid=all(v is not None for v in values)
                summaries.append({'group':group,'model':model,'metric':metric,'num_seeds':0 if zero else 3,
                    'mean':float(np.mean(values)) if valid else None,
                    'std':float(np.std(values,ddof=1)) if valid and not zero and model!='prior' else None})
    output=portable_path(output); output.mkdir(parents=True,exist_ok=True)
    write_json(output/'summary.json',summaries)
    write_json(output/'seed_metrics.json',seed_rows)
    import csv
    for filename,rows in [('summary.csv',summaries),('seed_metrics.csv',seed_rows)]:
        with (output/filename).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return summaries,seed_rows
