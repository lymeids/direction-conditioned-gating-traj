"""Run four checks on all three supplementary models, including direct routing checks."""
import unittest
import torch
import test_had_suite as original
from had_data import inputs
from had_models import build_model, count_params, EMB
from m5_ablation_models import GateAblation,VARIANTS


class GateTests(original.PrototypeTests):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.models = {'CV':build_model('CV'),**{n:GateAblation(n).eval() for n in VARIANTS}}
        print('Models under test',VARIANTS)

    @torch.no_grad()
    def test_causal_history_prefix(self):
        for name in VARIANTS:
            net = self.models[name]
            b = self.batch
            _,ref = net(*inputs(b),trace=True)
            for cut in range(1,5):
                with self.subTest(name=name,prefix=cut):
                    changed = dict(b,history=b['history'].clone())
                    changed['history'][:,:,cut:] += 12*torch.randn_like(changed['history'][:,:,cut:])
                    _,out = net(*inputs(changed),trace=True)
                    for key in ('hidden','forget'):
                        self.same(out[key][:,:,:cut],ref[key][:,:,:cut])
                    self.assertFalse(torch.equal(out['hidden'][:,:,cut],ref['hidden'][:,:,cut]))

    def test_parameter_parity(self):
        for name,expected in zip(VARIANTS,(25200,25264,25572)):
            with self.subTest(model=name):
                net = self.models[name]
                n = count_params(net)
                self.assertEqual(n,expected)
                self.assertLessEqual(abs(n/25264-1),.05)
                self.assertEqual(net.social.direction.num_embeddings,1 if name=='OutputGate_Sym' else 9)
                m,z = torch.randn(2,4,EMB).unbind()
                df,do = net.route(m,z)
                if name=='OutputGate_Sym':
                    self.assertIsNone(df)
                if name=='Decoupled_DualGate':
                    self.same(df,net.mod_forget(m))
                    self.same(do,net.mod_output(z))
                for x,y in ((m,torch.zeros_like(z)),(torch.zeros_like(m),z)):
                    f,o = net.route(x,y)
                    if f is not None:
                        self.assertEqual(bool(f.any()),name=='BothGates' or x is m)
                    self.assertEqual(bool(o.any()),name!='Decoupled_DualGate' or y is z)
                pred = net(*inputs(self.batch))
                pred[self.batch['agent_mask']].square().mean().backward()
                for key,p in net.named_parameters():
                    self.assertIsNotNone(p.grad,key)
                    self.assertTrue(p.grad.isfinite().all(),key)
                    self.assertGreater(p.grad.abs().max().item(),0.,key)
                print(name,n,f'{100*(n/25264-1):+.4f}%','routing and gradients OK')


if __name__=='__main__':
    unittest.main(verbosity=2)
