"""Download only the published inputs needed for benchmark reproduction."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='data/emorama3d')
    p.add_argument('--revision',default='60ce8837fd77b16cef2e0333377e84e53909dd26')
    a=p.parse_args()
    snapshot_download('SII-iDVX/EmoRama3D',repo_type='dataset',revision=a.revision,
        local_dir=Path(a.output),allow_patterns=['Emotion/**','Panorama/**','Cubemap/**','sources.csv','README.md'])
