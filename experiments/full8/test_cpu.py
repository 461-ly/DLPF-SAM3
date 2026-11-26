"""Local CPU qualification; no SAM3 construction, CUDA, GT dataset or network."""
import ast,hashlib,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from a10_bootstrap import ensure_cache,publish,lease
ensure_cache()
import full8_common as common
import numpy as np
import torch

class Qualification(unittest.TestCase):
    def test_all_python_syntax(self):
        for p in HERE.rglob('*.py'):
            if '__pycache__' not in p.parts:ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))

    def test_package_sha(self):
        self.assertGreater(len(common.verify_package()['files']),200)

    def test_frozen_portable_and_core_sources(self):
        origin=json.loads((HERE/'SOURCE_ORIGINS.json').read_text())
        self.assertGreater(len(origin['frozen_files']),200)
        for item in origin['frozen_files']:self.assertEqual(common.sha(HERE/item['path']),item['sha256'])
        method=json.loads((HERE/'frozen_method.json').read_text())
        for name,digest in method['core_sources'].items():self.assertEqual(common.sha(common.METHOD/name),digest)
        self.assertEqual(method['description']['AWM_frozen'],True)

    def test_scopes(self):
        with self.assertRaises(ValueError):common.expected_counts(dict(scope_id='full8',datasets={}))
        r=dict(scope_id='dev800',formal_full8=False,datasets={x:{} for x in common.DATASETS})
        self.assertEqual(sum(common.expected_counts(r).values()),800)
        r.update(scope_id='full8',formal_full8=True,full8_explicitly_authorized=True)
        self.assertEqual(sum(common.expected_counts(r).values()),25608)
        r['full8_explicitly_authorized']=False
        with self.assertRaises(ValueError):common.expected_counts(r)

    def test_cli_requires_permissions_before_paths(self):
        with tempfile.TemporaryDirectory() as d:
            for args,expected in [(['prepare','--scope','full8'],'Full8 prepare requires'),
                                  (['smoke-single'],'GPU smoke requires'),(['run'],'Inference requires')]:
                p=subprocess.run([sys.executable,'-B',str(HERE/'a10.py'),*args,'--paths','not_a_config.json','--output',d],capture_output=True,text=True)
                self.assertNotEqual(p.returncode,0);self.assertIn(expected,p.stderr)
                self.assertFalse((Path(d)/'registration.json').exists())

    def test_config_interpreter_not_dereferenced_and_env(self):
        from settings import read_settings,environment,DATASETS
        with tempfile.TemporaryDirectory() as d:
            cfg=dict(python=str(Path(d)/'venv'/'python'),checkpoint=str(Path(d)/'sam3.pt'),nltk_data=d,
                     data={x:d for x in DATASETS},gpus=['0','1'],min_free_mib=20000)
            f=Path(d)/'paths.json';f.write_text(json.dumps(cfg))
            with patch.object(Path,'resolve',side_effect=AssertionError('must not dereference Python')):actual=read_settings(f,False)
            self.assertEqual(actual['python'],cfg['python'])
            env=environment(actual,'GPU-test')
            self.assertEqual(env['XDG_CACHE_HOME'],os.environ['XDG_CACHE_HOME'])
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'GPU-test');self.assertEqual(env['PYTHONNOUSERSITE'],'1')

    def test_2080_dual_gpu_config(self):
        from settings import read_settings
        cfg=json.loads((HERE/'server_paths.example.json').read_text())
        self.assertEqual(cfg['gpus'],['0','1'])
        self.assertEqual(cfg['python'],'/absolute/path/to/venv/bin/python')
        self.assertEqual(cfg['checkpoint'],'/absolute/path/to/weights/sam3.pt')
        self.assertNotIn('/private/',json.dumps(cfg))
        with tempfile.TemporaryDirectory() as d:
            # Posix absolute paths are evaluated by Linux; local Windows tests use valid local absolutes.
            cfg.update(python=str(Path(d)/'python'),checkpoint=str(Path(d)/'sam3.pt'),nltk_data=d,data={x:d for x in common.DATASETS})
            p=Path(d)/'paths.json';p.write_text(json.dumps(cfg))
            self.assertEqual(read_settings(p,False)['gpus'],['0','1'])
        origins=json.loads((HERE/'SOURCE_ORIGINS.json').read_text())
        self.assertFalse((HERE/'nltk_data/corpora/wordnet.zip').exists())
        self.assertEqual(common.ARMS,('full_method',));self.assertEqual(common.KEYS,{'full_method'})

    def test_immutable_json_tuple_resume_and_lock(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'receipt.json';publish(p,dict(x=(1,2)));publish(p,dict(x=[1,2]))
            with self.assertRaises(RuntimeError):publish(p,dict(x=[2]))
            with lease(Path(d)/'lock'):
                with self.assertRaises(RuntimeError):
                    with lease(Path(d)/'lock'):pass
            self.assertEqual(json.loads(p.read_text()),dict(x=[1,2]))

    def test_actual_roster(self):
        rows=json.loads((HERE/'dev800_identity_roster.json').read_text())
        self.assertEqual(len(rows),800)
        for ds in common.DATASETS:
            group=[x for x in rows if x['dataset']==ds]
            self.assertEqual(len(group),100);self.assertEqual(len({x['dataset_index'] for x in group}),100)
            self.assertTrue(all(0<=x['dataset_index']<common.COUNTS[ds] for x in group))
        self.assertTrue(all(0<=x['dataset_index']<500 for x in rows if x['dataset']=='city_scapes'))

    def make_banks(self):
        from complement_relation import build_contexts
        class Encoder:
            cache={}
            def __call__(self,texts):
                table={'cat':[1.,0.,0.],'a cat':[.9,.1,0.],'dog':[.8,.2,0.],'a dog':[.7,.3,0.],'tree':[0.,0.,1.]}
                return torch.tensor([table[t] for t in texts])
        class ForbiddenOld:
            def __getattr__(self,k):raise AssertionError('old context read: '+k)
        projection=torch.nn.Linear(3,3,bias=False)
        with torch.no_grad():projection.weight.copy_(torch.eye(3))
        model=SimpleNamespace(prompts=['cat','dog','tree'],class_of_prompt=torch.tensor([0,1,2]),text_encoder=Encoder(),device='cpu',
            sam3=SimpleNamespace(backbone=SimpleNamespace(language_backbone=SimpleNamespace(resizer=projection))),context=ForbiddenOld())
        bank=build_contexts(model,{0:['a cat'],1:['a dog'],2:[]},pool_fn=lambda x:x)['complement_relation']
        return bank

    def test_same_A_Q_rule_absence_no_wordnet(self):
        bank=self.make_banks()
        self.assertTrue(torch.equal(bank.anchor_bank.tokens[0,0],torch.tensor([.9,.1,0.])))
        i=bank.auxiliary_rows[0,'a cat']
        self.assertTrue(torch.equal(bank.auxiliary_bank.tokens[i,0],torch.tensor([1.,0.,0.])))
        self.assertTrue(bank.anchor_bank.mask[2,0]);self.assertEqual(float(bank.anchor_bank.tokens[2,0].abs().sum()),0.)
        self.assertTrue(torch.equal(bank.anchor_bank.tokens[0,1:],bank.auxiliary_bank.tokens[i,1:]))
        for k in ('wordnet_used','original_context_values_read','original_context_masks_read'):self.assertFalse(bank.metadata[k])

    def test_static_bank_lossless_resume_and_tamper(self):
        from context_cache import freeze_bank
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);spec=dict(registration_sha256='a'*64)
            bank=self.make_banks();saved=freeze_bank(bank,root,spec,publish,common.save_npz)
            again=freeze_bank(self.make_banks(),root,spec,publish,common.save_npz)
            self.assertTrue(torch.equal(saved.anchor_bank.tokens,again.anchor_bank.tokens))
            with self.assertRaises(ValueError):freeze_bank(bank,root,dict(registration_sha256='b'*64),publish,common.save_npz)
            p=root/'bank.npz';p.write_bytes(p.read_bytes()+b'bad')
            with self.assertRaises(ValueError):freeze_bank(bank,root,spec,publish,common.save_npz)

    def test_evaluation_GT_barrier(self):
        import fullmethod_evaluate as evaluation
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'registration.json';f.write_text('{}')
            reg=dict(scope_id='dev800',formal_full8=False,datasets={x:{} for x in common.DATASETS})
            with patch.object(evaluation,'registration',return_value=reg),patch.object(evaluation,'inspect_dataset',return_value=set()),patch.object(evaluation,'imported',side_effect=AssertionError('GT import before sealing')):
                with self.assertRaisesRegex(ValueError,'INCOMPLETE_PREDICTIONS'):evaluation.evaluate(f,Path(d)/'predictions',Path(d)/'evaluation')

    def test_prediction_orphan_blocks_resume(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'predictions'/'voc21';folder.mkdir(parents=True)
            (folder/'voc21_000000.npz').write_bytes(b'incomplete')
            reg=dict(datasets=dict(voc21=dict(rows=[dict(task_id='voc21_000000')])) )
            with self.assertRaisesRegex(ValueError,'ORPHAN_ARTIFACT_PRESERVED'):common.inspect_dataset(Path(d)/'registration.json','voc21',reg=reg)
            self.assertTrue((folder/'voc21_000000.npz').exists())

    def test_no_automatic_install_network_or_kill(self):
        for name in ('a10.py','cpu_stage.py','gpu_stage.py','supervision.py'):
            text=(HERE/name).read_text()
            for forbidden in ('pip install','conda install','ssh ', 'scp ', 'os.kill(','.kill(','.terminate('):self.assertNotIn(forbidden,text)


    def test_one_fullmethod_and_frozen_GVRR(self):
        from efficiency_postprocess import audit_chain,CHAIN_SHA256
        audit=audit_chain(HERE/'efficiency_vendor/fgs_tgv_20261024',require_runtime_dependencies=False)
        self.assertEqual(audit['chain_sha256'],CHAIN_SHA256)
        self.assertEqual(audit['mathematical_parameters']['tgv_iterations'],500)
        self.assertEqual(audit['timeout_seconds'],300.)
        s=(HERE/'fullmethod_worker.py').read_text()
        tree=ast.parse(s);infer=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='infer')
        calls=[x for x in ast.walk(infer) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='run_image']
        self.assertEqual(len(calls),1)
        self.assertIn("selected_methods={'awm','safe_k3'}",s)
        self.assertNotIn('pilot.observe',s);self.assertIn('replacement_only_initialization(segmentor)',s)
        self.assertIn('WORDNET_QUERY_FORBIDDEN_IN_FULL_METHOD',s)
        self.assertNotIn('reference_init',s)

    def test_fullmethod_background_after_refinement(self):
        import fullmethod_worker as worker
        class CUDA:
            def synchronize(self):pass
            def max_memory_allocated(self):return 0
            def max_memory_reserved(self):return 0
        runtime=SimpleNamespace(torch=SimpleNamespace(cuda=CUDA()),background=0)
        rgb=__import__('PIL.Image',fromlist=['Image']).fromarray(np.zeros((2,2,3),np.uint8))
        source=np.full((2,2,2),.3,np.float32)
        class Chain:
            source_audit=dict(chain_sha256='a'*64);last_diagnostics=dict(GT_read=False)
            def __call__(self,rgb,scores):
                self.calls=getattr(self,'calls',0)+1;out=scores.copy();out[1]=.7;return out
        chain=Chain()
        with patch.object(worker,'infer',return_value=(source,dict(peak_cuda_allocated_bytes=0,peak_cuda_reserved_bytes=0))) as call:
            y,trace=worker.complete(runtime,rgb,None,None,None,chain)
            self.assertTrue((y==1).all());self.assertEqual(call.call_count,1);self.assertEqual(chain.calls,1)

    def test_numerical_nonfinite_blocks(self):
        import fullmethod_worker as worker
        a=np.ones((2,2,2),np.float32)*.5;b=a.copy();b[0,0,0]=np.nan
        with self.assertRaises(ValueError):worker.numerical(a,b,None,dict(max_abs=.02,mean_abs=.0005,minimum_label_tolerance=4,label_difference_fraction=.001))

if __name__=='__main__':unittest.main(verbosity=2)
