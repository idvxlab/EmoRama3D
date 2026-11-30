"""Content identities shared by preflight, training and evaluation."""
import hashlib
import json
from pathlib import Path
from .paths import portable_path


def sha256(path):
    h=hashlib.sha256()
    with portable_path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def code_fingerprint():
    return digest({p.name:sha256(p) for p in sorted(portable_path(__file__).parent.glob('*.py'))})


def data_identity(config):
    from .data import load_distributions
    rows = load_distributions(config['paths']['distributions'])
    identity = digest(rows)
    return {"dataset_fingerprint":identity,
            "annotations_fingerprint":identity,
            "split_fingerprint":sha256(config['paths']['split_manifest']),
            "code_fingerprint":code_fingerprint()}


def write_json(path, value):
    path=portable_path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)
