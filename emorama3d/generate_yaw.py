"""Generate optional training ERP rotations from the published Panorama directory."""
import argparse
import numpy as np
from PIL import Image
from .config import load_config
from .data import load_distributions, cache_paths
from .paths import portable_path
from .provenance import sha256, write_json

# Preserve the original experiment's view ordering, including its training order.
ANGLES = {0:0, 1:72, 2:144, 3:216, 4:288, 5:36, 6:108, 7:180, 8:252, 9:324}

def generate(c):
    root=portable_path(c['paths']['yaw_dir'])
    samples=[]
    for row in load_distributions(c['paths']['distributions']):
        sid=row['sample_id']
        source=cache_paths(c['paths']['dataset_root'],sid,'equirectangular')[0]
        with Image.open(source) as im: pixels=np.asarray(im.convert('RGB'))
        h,w=pixels.shape[:2]
        if w!=2*h: raise ValueError(f'Expected 2:1 panorama: {source}')
        folder=root/sid;folder.mkdir(parents=True,exist_ok=True)
        for view,angle in ANGLES.items():
            if view:
                Image.fromarray(np.roll(pixels,-round(w*angle/360),axis=1)).save(folder/f'yaw_{view:02d}.png')
        samples.append({'sample_id':sid,'width':w,'height':h,'source_sha256':sha256(source)})
    write_json(root/'manifest.json',{'version':'yaw','angles_degrees':ANGLES,
        'train_views':list(range(10)),'eval_views':[0],'samples':samples})
    print(f'Generated {len(samples)*9} images in {root}; view 0 reuses Panorama.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/base.yaml');p.add_argument('--project-root')
    a=p.parse_args();generate(load_config(a.config,a.project_root))

if __name__=='__main__':main()
