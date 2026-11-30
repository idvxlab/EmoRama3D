"""CPU regression checks for the Benchmark protocol, no model downloads."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image
from emorama3d.config import DEFAULT_CONFIG, validate_config
from emorama3d.constants import EMOTION_LABELS,VAD_DIMENSIONS
from emorama3d.data import extract_targets,validate_distribution,BenchmarkDataset
from emorama3d.losses import top3_rank_loss,affect_loss,stack_targets
from emorama3d.models import DistributionHead,probabilities_from_logits,QwenZeroShotPredictor
from emorama3d.metrics import compute_metrics,ranking_scores,validate_prediction
from emorama3d.splits import build_split_manifest,validate_split_manifest
from emorama3d.train import train_one_run,budget,set_seed
from unittest.mock import patch


def record(i=0):
    counts=[6,0,0,0,0,0,7]
    return {'sample_id':f's{i}r0','scene_id':f's{i}','render_id':'r0','num_raters':13,
        'vad':{d:{'n':13,'counts':counts,'pmf_raw':[c/13 for c in counts]} for d in VAD_DIMENSIONS},
        'emotion':{k:{'count':i%7,'n':13,'prevalence_raw':(i%7)/13} for k in EMOTION_LABELS},
        'auxiliary_emotion':{'no_obvious_feeling':{'count':2,'n':13,'prevalence_raw':2/13}}}


class TinyFrozenModel(nn.Module):
    """Image-driven task-head smoke, explicitly not a real backbone benchmark."""
    def __init__(self,c):
        super().__init__(); self.backbone=nn.Identity()
        self.head=DistributionHead(3,8,0.,c['training']['loss_weights']['dist']>0)
    def forward(self,items):
        features=[]
        for item in items:
            views=[]
            for path in item.image_paths:
                with Image.open(path) as im: views.append(np.asarray(im).mean((0,1))/255)
            features.append(views)
        return self.head(torch.tensor(np.array(features),dtype=torch.float32,device=next(self.head.parameters()).device))


class RawProtocolTests(unittest.TestCase):
    def test_launcher_matrix_and_cli_fingerprints(self):
        from emorama3d.launch import make_plan,STAGES
        from emorama3d.train import build_parser,config_identity,apply_training_args
        c=copy.deepcopy(DEFAULT_CONFIG)
        expected={'supervision':120,'main':60,'input':60,'yaw':90,'zero_shot':1}
        self.assertEqual(tuple(expected),STAGES)
        weights={'baseline':(.25,0.,0.),'distribution':(.25,.1,0.),'ranking':(.25,0.,.1),'full':(.25,.1,.1)}
        preflight={'image_fingerprint':'test'}; paths=set()
        with patch('emorama3d.launch.data_identity',return_value={}), \
             patch('emorama3d.train.data_identity',return_value={}):
            for stage in (*STAGES,'smoke'):
                plan=make_plan(c,stage,preflight)
                self.assertEqual(len(plan['jobs']),5 if stage=='smoke' else expected[stage])
                for j in plan['jobs']:
                    arm=j['group'] if stage=='supervision' else ('baseline' if stage=='zero_shot' else 'full')
                    self.assertEqual(j['supervision'],arm)
                    self.assertEqual(tuple(j[k] for k in ('variance','dist','top3')),weights[arm])
                    self.assertIn('outputs',j['run_dir'])
                    args=build_parser().parse_args(j['arguments'])
                    actual=copy.deepcopy(c); apply_training_args(actual,args)
                    fp,_=config_identity(actual,j['model'],preflight,stage=='smoke')
                    self.assertEqual(fp,j['config_fingerprint'])
                    if stage!='smoke': paths.add(j['run_dir'])
                if stage not in ('smoke','zero_shot'):
                    for group,model in {(j['group'],j['model']) for j in plan['jobs']}:
                        jobs=[j for j in plan['jobs'] if (j['group'],j['model'])==(group,model)]
                        self.assertEqual({(j['fold'],j['seed']) for j in jobs},{(f,s) for f in range(5) for s in (42,677,3407)})
                        self.assertEqual(len({(j['variance'],j['dist'],j['top3']) for j in jobs}),1)
            for old_stage in ('variance','aux_weights'):
                with self.assertRaises(ValueError): make_plan(c,old_stage,preflight)
        self.assertEqual(len(paths),271)

    def test_fixed_config_and_cli_reject_weight_search(self):
        from emorama3d.train import build_parser,apply_training_args
        for key,bad in (('variance',.1),('variance',.5),('variance',1.),('dist',.25),('top3',.5)):
            c=copy.deepcopy(DEFAULT_CONFIG); c['training']['loss_weights'][key]=bad
            with self.assertRaisesRegex(ValueError,'Fixed protocol'): validate_config(c)
            args=build_parser().parse_args(['--model','siglip','--lambda-'+key,str(bad)])
            with self.assertRaisesRegex(ValueError,'Fixed protocol'): apply_training_args(copy.deepcopy(DEFAULT_CONFIG),args)
        for arm in ('baseline','distribution','ranking','full'):
            c=copy.deepcopy(DEFAULT_CONFIG)
            apply_training_args(c,build_parser().parse_args(['--model','siglip','--supervision',arm]))
            validate_config(c)
        c=copy.deepcopy(DEFAULT_CONFIG)
        apply_training_args(c,build_parser().parse_args(['--model','qwen3_vl_zero_shot']))
        self.assertEqual(c['training']['supervision'],'baseline')
        self.assertEqual(c['training']['loss_weights']['dist'],0.)
        old=copy.deepcopy(DEFAULT_CONFIG); old['protocol']='unsupported'
        with self.assertRaises(ValueError): validate_config(old)

    def test_all_dry_run_ignores_old_selections_and_preserves_resume(self):
        from emorama3d import launch
        from emorama3d.train import apply_training_args,build_parser
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            c=copy.deepcopy(DEFAULT_CONFIG); c['paths']['runs_dir']=directory
            plans=Path(directory)/'plans'; plans.mkdir()
            for name in ('variance','aux_weights','supervision'):
                (plans/f'selection_{name}.json').write_text('invalid old selection must never be read')
            with patch.object(launch,'load_config',return_value=c), \
                 patch.object(launch,'require_preflight',return_value={'image_fingerprint':'test'}), \
                 patch.object(launch,'data_identity',return_value={}), \
                 patch('emorama3d.train.data_identity',return_value={}), \
                 patch.object(launch.subprocess,'run') as subprocess_run, \
                 patch('sys.argv',['launch','--suite','all','--dry-run']):
                launch.main(); launch.main()
                subprocess_run.assert_not_called()
                plan=json.loads((plans/'paper.json').read_text())
                self.assertEqual(len(plan['jobs']),331)
                self.assertFalse((plans/'variance.json').exists())
                self.assertFalse((plans/'aux_weights.json').exists())
                j=plan['jobs'][0]; run=Path(j['run_dir']); run.mkdir(parents=True)
                manifest={'status':'complete','smoke':False,'config_fingerprint':j['config_fingerprint']}
                (run/'run_manifest.json').write_text(json.dumps(manifest))
                self.assertTrue(launch.completed(j))
                self.assertFalse(launch.completed({**j,'config_fingerprint':'old'}))

    def test_run_records_fixed_weights_and_completed_run_reuse(self):
        from emorama3d import train
        from contextlib import redirect_stdout
        from io import StringIO
        rows=[record(i) for i in range(12)]
        split=build_split_manifest(rows)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            c=copy.deepcopy(DEFAULT_CONFIG); c['paths']['runs_dir']=directory
            args=train.build_parser().parse_args(['--model','prior','--seed','42','--fold','0'])
            log=StringIO()
            with patch.object(train,'load_config',return_value=c), \
                 patch.object(train,'require_preflight',return_value={'image_fingerprint':'test'}), \
                 patch.object(train,'load_distributions',return_value=rows), \
                 patch.object(train,'load_split_manifest',return_value=split), \
                 patch.object(train,'data_identity',return_value={}), redirect_stdout(log):
                output=train.run(args)
                before=(output/'run_manifest.json').read_bytes()
                self.assertEqual(train.run(args),output)
                self.assertEqual((output/'run_manifest.json').read_bytes(),before)
            manifest=json.loads(before)
            resolved=json.loads((output/'config.resolved.json').read_text())
            for key,value in {'variance':.25,'dist':.1,'top3':.1}.items():
                self.assertEqual(manifest['loss_weights'][key],value)
                self.assertEqual(resolved['training']['loss_weights'][key],value)
            self.assertEqual(manifest['supervision'],'full')
            self.assertFalse(manifest['loss_applied'])
            self.assertIn('"loss_weights"',log.getvalue())

    def test_population_moments_and_prevalence(self):
        r=record(6); validate_distribution(r); t=extract_targets(r)
        values=np.array([1]*6+[7]*7)
        self.assertAlmostEqual(t['vad_mean'][0],values.mean())
        self.assertAlmostEqual(t['vad_variance'][0],values.var(ddof=0))
        self.assertNotAlmostEqual(t['vad_variance'][0],values.var(ddof=1))
        self.assertGreater(sum(t['emotion']),1)
        self.assertNotIn('pmf_raw',t)
        self.assertIn('pmf_raw',extract_targets(r,include_pmf=True))
        r['vad']['valence']['pmf_smoothed']=[1/7]*7
        with self.assertRaises(ValueError): validate_distribution(r)
        with self.assertRaises(ValueError): extract_targets(record(),'smoothed')

    def test_top3_ties_zero_gradient_and_sample_weighting(self):
        target=torch.tensor([[.9,.7,.5,.5,.1,0,0,0,0],[1.,1,1,1,1,1,1,1,1]])
        logits=torch.zeros_like(target,requires_grad=True)
        loss=top3_rank_loss(logits,target)
        self.assertAlmostEqual(loss.item(),np.log(2)/2,places=6)
        loss.backward()
        self.assertTrue(torch.all(logits.grad[0,:4]<0))
        self.assertTrue(torch.all(logits.grad[0,4:]>0))
        self.assertTrue(torch.all(logits.grad[1]==0))
        # Improving every positive relative to every negative must lower the loss.
        better=torch.tensor([[2.,2,2,2,-2,-2,-2,-2,-2]])
        self.assertLess(top3_rank_loss(better,target[:1]),np.log(2))

    def test_heads_ablation_and_losses(self):
        set_seed(42); plain=DistributionHead(4,8,0.)
        set_seed(42); aux=DistributionHead(4,8,0.,True)
        for k,v in plain.state_dict().items(): self.assertTrue(torch.equal(v,aux.state_dict()[k]))
        self.assertFalse(hasattr(plain,'vad_head'))
        outputs=aux(torch.ones(2,6,4))
        self.assertEqual(outputs['vad_logits'].shape,(2,3,7))
        targets={k:torch.tensor([extract_targets(record(3),include_pmf=True)[k]]*2) for k in extract_targets(record(3),include_pmf=True)}
        w=copy.deepcopy(DEFAULT_CONFIG['training']['loss_weights']);w.update(dist=.1,top3=.1)
        loss,log=affect_loss(outputs,targets,w);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertIsNotNone(aux.vad_head.weight.grad)
        self.assertAlmostEqual(log['total'],sum(log[f'weighted_{k}'] for k in w),places=6)
        aux.eval();out=aux(torch.ones(2,6,4));self.assertNotIn('vad_logits',out)
        p=probabilities_from_logits(out)
        self.assertEqual(set(p),{'vad_mean','vad_variance','emotion','auxiliary'})

    def test_metrics_ties_and_r2(self):
        a=ranking_scores([1]*9,[1]*9)
        self.assertEqual(a['top1_accuracy'],1.)
        self.assertEqual(a['hit_at_3'],1.)
        self.assertAlmostEqual(a['top3_recall'],1/3)
        rows=[record(i) for i in range(2)]
        rows[1]['vad']={d:{'n':13,'counts':[0,0,0,13,0,0,0],'pmf_raw':[0,0,0,1,0,0,0]} for d in VAD_DIMENSIONS}
        targets=[extract_targets(r) for r in rows]
        metrics=compute_metrics(targets,rows)
        self.assertEqual(metrics['vad_mean_r2']['macro'],1)
        self.assertEqual(metrics['emotion_brier']['macro'],0)
        self.assertNotIn('vad_emd',metrics)
        self.assertNotIn('vad_js',metrics)
        bad=copy.deepcopy(targets[0]);bad['vad_mean'][0]=float('nan')
        with self.assertRaises(ValueError): validate_prediction(bad)

    def test_zero_shot_schema(self):
        value={'vad_mean':dict.fromkeys(VAD_DIMENSIONS,4.),'vad_variance':dict.fromkeys(VAD_DIMENSIONS,1.),
               'emotion':dict.fromkeys(EMOTION_LABELS,.2),'no_obvious_feeling':.1}
        p=QwenZeroShotPredictor.parse_response('```json\n'+json.dumps(value)+'\n```')
        self.assertAlmostEqual(sum(p['emotion']),1.6)
        value['vad_variance']['arousal']=10
        with self.assertRaises(ValueError): QwenZeroShotPredictor.parse_response(json.dumps(value))

    def test_scene_partition_and_yaw_budgets(self):
        rows=[record(i) for i in range(12)];variant=copy.deepcopy(rows[0]);variant.update(sample_id='s0r1',render_id='r1');rows.append(variant)
        m=build_split_manifest(rows);validate_split_manifest(m,rows)
        for f in m['folds']:
            for part in ('train','validation','test'):
                self.assertEqual('s0r0' in f[f'{part}_sample_ids'],'s0r1' in f[f'{part}_sample_ids'])
        broken=copy.deepcopy(m);broken['folds'][0]['train_scene_ids'].append(broken['folds'][0]['test_scene_ids'][0])
        with self.assertRaises(ValueError):validate_split_manifest(broken,rows)
        c=copy.deepcopy(DEFAULT_CONFIG);c['training'].update(input_kind='equirectangular',fixed_epochs=True)
        c['training']['augmentation']='repeat10';repeat=budget(c,'siglip',7)
        c['training']['augmentation']='yaw10';yaw=budget(c,'siglip',7)
        self.assertEqual(repeat,yaw);self.assertEqual(yaw['train_items_per_epoch'],70)

    def test_short_train_checkpoint_and_item_expansion(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix='raw_test_') as tmp:
            base=Path(tmp);rows=[record(i) for i in range(8)]
            for r in rows:
                p=base/'images'/r['sample_id'];p.mkdir(parents=True)
                Image.new('RGB',(4,2),(30,60,90)).save(p/'equirectangular.png')
                yaw=base/'yaw_views/yaw'/r['sample_id'];yaw.mkdir(parents=True)
                for i in range(1,10):Image.new('RGB',(4,2),(30,60,90)).save(yaw/f'yaw_{i:02d}.png')
            repeat=BenchmarkDataset(rows,base,'equirectangular','repeat10')
            yaw=BenchmarkDataset(rows,base,'equirectangular','yaw10')
            self.assertEqual(len(repeat),80);self.assertEqual(len(yaw),80)
            self.assertEqual(len({repeat[i].image_paths for i in range(10)}),1)
            self.assertEqual(len({yaw[i].image_paths for i in range(10)}),10)
            c=copy.deepcopy(DEFAULT_CONFIG);c['paths']['dataset_root']=str(base)
            c['training'].update(input_kind='equirectangular',siglip_max_epochs=2,fixed_epochs=True,batch_size=2,effective_batch_size=4)
            c['training']['loss_weights'].update(dist=.1,top3=.1);validate_config(c)
            out=base/'run';out.mkdir();set_seed(42)
            pred,summary=train_one_run('siglip',{'train':rows[:5],'validation':rows[5:6],'test':rows[6:]},c,{},42,out,
                                       model_factory=lambda name,config:TinyFrozenModel(config))
            self.assertEqual(summary['actual_optimizer_steps'],4)
            self.assertEqual(len(pred),2);self.assertTrue((out/'checkpoint.pt').is_file())
            history=json.loads((out/'history.json').read_text())
            self.assertTrue(all(e['train_items']==5 for e in history))
            for entry in history:
                for key,value in {'variance':.25,'dist':.1,'top3':.1}.items():
                    self.assertEqual(entry['loss_components']['weight_'+key],value)


if __name__=='__main__': unittest.main()
