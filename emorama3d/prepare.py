"""Prepare published aggregate labels, fixed scene splits, and base image inputs."""
import argparse
import json
from .paths import portable_path
from PIL import Image
from .config import load_config
from .constants import PROTOCOL_VERSION
from .data import load_distributions, cache_paths
from .splits import validate_split_manifest
from .yaw_views import load_angles, relative_path
from .provenance import sha256, write_json, data_identity, digest


def prepare(c, check_images=True):
    records=load_distributions(c['paths']['distributions'])
    count=sum(r['num_raters'] for r in records)
    reference=portable_path(c['paths']['reference_split_manifest'])
    settings=c['split']
    if reference.exists():
        old=json.loads(reference.read_text(encoding='utf-8'))
        validate_split_manifest(old,records)
        split={k:v for k,v in old.items() if k not in ('source_files','training_seeds')}
    else:
        raise FileNotFoundError(f'Bundled paper split is required: {reference}')
    split['training_seeds']=settings['training_seeds']
    split['protocol']=PROTOCOL_VERSION
    validate_split_manifest(split,records)
    target=portable_path(c['paths']['split_manifest'])
    if target.exists() and json.loads(target.read_text(encoding='utf-8'))!=split:
        raise ValueError('Existing raw split differs; refusing to overwrite')
    write_json(target,split)
    report={**data_identity(c),'protocol':PROTOCOL_VERSION,'samples':len(records),
            'scenes':len({r['scene_id'] for r in records}),'annotations':count,
            'raters_per_sample':13,'images_checked':False}
    inventory=[]
    if check_images:
        for r in records:
            paths=cache_paths(c['paths']['dataset_root'],r['sample_id'],'cubemap')
            paths+=cache_paths(c['paths']['dataset_root'],r['sample_id'],'equirectangular')
            for p in paths:
                with Image.open(p) as im:
                    expected=(1024,512) if p==paths[-1] else (512,512)
                    if im.size!=expected or im.mode!='RGB':
                        raise ValueError(f'Unexpected dimensions/mode: {p}')
                stat=p.stat()
                inventory.append({'path':p.relative_to(c['paths']['dataset_root']).as_posix(),
                                  'size':stat.st_size,'mtime_ns':stat.st_mtime_ns})
        report.update(images_checked=True,images=inventory,
                      image_fingerprint=digest(inventory),annotation_validation='public aggregate counts only')
    report['budget_by_fold']={}
    for f in split['folds']:
        n=len(f['train_sample_ids']); batch=c['training']['batch_size']; accum=c['training']['effective_batch_size']//batch
        import math
        report['budget_by_fold'][str(f['fold'])]={a:{'items':n*m,'optimizer_steps_per_epoch':math.ceil(math.ceil(n*m/batch)/accum)}
                                                  for a,m in [('original',1),('repeat10',10),('yaw10',10)]}
    write_json(target.parent/'preflight.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('images','budget_by_fold')},indent=2))
    return report


def require_preflight(c, images=True):
    p=portable_path(c['paths']['split_manifest']).parent/'preflight.json'
    report=json.loads(p.read_text(encoding='utf-8'))
    for k,v in data_identity(c).items():
        if report.get(k)!=v:
            raise ValueError(f'Stale preflight ({k}); rerun prepare')
    if images:
        if not report['images_checked']:
            raise ValueError('Preflight must check images before visual training')
        for item in report['images']:
            stat=(portable_path(c['paths']['dataset_root'])/portable_path(item['path'])).stat()
            if (stat.st_size,stat.st_mtime_ns)!=(item['size'],item['mtime_ns']):
                raise ValueError('Image cache changed; rerun prepare')
    if c.get('training',{}).get('augmentation') == 'yaw10':
        require_yaw(c)
    return report


def require_yaw(c):
    angles, meta=load_angles(c['paths']['dataset_root'],c['paths']['yaw_dir'])
    rows=load_distributions(c['paths']['distributions'])
    by_id={r['sample_id']:r for r in meta['samples']}
    if set(by_id)!={r['sample_id'] for r in rows}:
        raise ValueError('Yaw sample coverage differs; regenerate yaw')
    for r in rows:
        sid=r['sample_id']
        source=cache_paths(c['paths']['dataset_root'],sid,'equirectangular')[0]
        if sha256(source)!=by_id[sid]['source_sha256']:
            raise ValueError(f'Stale yaw source: {sid}; regenerate yaw')
        for view in range(1,10):
            if not relative_path(c['paths']['dataset_root'],sid,view,c['paths']['yaw_dir']).is_file():
                raise FileNotFoundError('Missing yaw images; run python -m emorama3d.generate_yaw')
    return angles


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/base.yaml')
    p.add_argument('--project-root')
    p.add_argument('--labels-only',action='store_true')
    a=p.parse_args(); prepare(load_config(a.config,a.project_root),not a.labels_only)


if __name__=='__main__': main()
