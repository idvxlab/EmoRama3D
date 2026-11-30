import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from emorama3d.config import DEFAULT_CONFIG
from emorama3d.data import load_distributions, cache_paths, BenchmarkDataset, extract_targets
from emorama3d.generate_yaw import generate, ANGLES
from emorama3d.metrics import compute_metrics
from test_benchmark import record

class PublicDatasetTests(unittest.TestCase):
    def test_public_paths_and_generated_yaw_pixels(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
            root=Path(d); dataset=root/'dataset'; yaw=root/'cache/yaw'
            r=record();r.update(scene_id='s0001',render_id='r01',sample_id='s0001r01')
            p=dataset/'Emotion/s0001/r01.json';p.parent.mkdir(parents=True);p.write_text(json.dumps(r))
            p=dataset/'Panorama/s0001/r01.png';p.parent.mkdir(parents=True)
            pixels=np.arange(8*16*3,dtype=np.uint8).reshape(8,16,3);Image.fromarray(pixels).save(p)
            records=load_distributions(dataset/'Emotion')
            self.assertEqual(cache_paths(dataset,r['sample_id'],'equirectangular'),[p])
            self.assertEqual(cache_paths(dataset,r['sample_id'],'cubemap')[0],dataset/'Cubemap/s0001/r01/front.png')
            c=copy.deepcopy(DEFAULT_CONFIG);c['paths'].update(distributions=str(dataset/'Emotion'),dataset_root=str(dataset),yaw_dir=str(yaw))
            generate(c)
            ds=BenchmarkDataset(records,dataset,'equirectangular','yaw10',yaw_dir=yaw)
            self.assertEqual(len(ds),10)
            for i in range(10):
                with Image.open(ds[i].image_paths[0]) as im:
                    np.testing.assert_array_equal(np.asarray(im),np.roll(pixels,-round(16*ANGLES[i]/360),axis=1))
            self.assertFalse((dataset/'yaw_views').exists())
            p=dataset/'Emotion/s0001/r01.json';r['render_id']='r02';p.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,'path/ID'):load_distributions(dataset/'Emotion')

    def test_nine_label_metrics_include_nof(self):
        rows=[record(i) for i in range(2)]
        predictions=[extract_targets(r) for r in rows]
        scores=compute_metrics(predictions,rows)
        self.assertEqual(scores['emotion9_mae'],0)
        self.assertLess(scores['emotion9_bernoulli_kl'],1e-6)
        for p in predictions:p['auxiliary']=1
        scores=compute_metrics(predictions,rows)
        self.assertAlmostEqual(scores['emotion9_mae'],(1-2/13)/9)
        self.assertTrue(np.isfinite(scores['emotion9_bernoulli_kl']))

if __name__=='__main__':unittest.main()
