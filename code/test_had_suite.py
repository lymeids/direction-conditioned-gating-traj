"""Run with the task Python interpreter. Only real validation inputs and in-memory perturbations."""
import unittest
import numpy as np
import torch
from had_data import Windows, inputs, offsets, features, interaction_geometry, ROOT
from had_eval import group_masks, Evaluator
from had_models import FAMILY, count_params, build_model


class PrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(42)
        cls.data = Windows("val")
        # Exercise dense and sparse traffic, every class and padding.
        cls.batch = cls.data[torch.cat((cls.data.widths.topk(3).indices, torch.arange(5)))]
        cls.models = {name: build_model(name).eval() for name in FAMILY}

    def same(self, a, b, tol=1e-6):
        err = (a - b).abs().max().item()
        self.assertLess(err, tol)
        return err

    @torch.no_grad()
    def test_no_future_leakage(self):
        b = self.batch
        changed = dict(b, future=torch.full_like(b["future"], torch.nan), dt_sec=b["dt_sec"].clone())
        changed["dt_sec"][:, 4:] = torch.nan
        for x, y in zip(features(*inputs(b)), features(*inputs(changed))):
            self.same(x, y)
        self.assertTrue(torch.equal(group_masks(*inputs(b)[:3]), group_masks(*inputs(changed)[:3])))
        for name, model in self.models.items():
            with self.subTest(model=name):
                self.same(model(*inputs(b)), model(*inputs(changed)))
        # Check all group memberships against the independent saved P3 cohort.
        groups = []
        for batch in self.data.batches(64, "cpu"):
            masks = group_masks(*inputs(batch)[:3])
            groups.append(masks[batch["agent_mask"]])
        groups = torch.cat(groups).numpy()
        with np.load(ROOT / "data/preexp_trainval_v2/p3_agent_metrics.npz") as ref:
            np.testing.assert_array_equal(groups[:, 4], ref["abrupt"])
            np.testing.assert_array_equal(groups[:, 5], ref["dynamic_close_vp"])
            np.testing.assert_array_equal(groups[:, 1], ref["agent_type"] == 1)
            np.testing.assert_array_equal(groups[:, 2], ref["agent_type"] == 2)
        print("Validation strata matched TASK-002:", groups.sum(0).tolist())
        # Exercise sliced ADE/FDE against direct indexing on real CV forecasts.
        pred, target = self.models["CV"](*inputs(b)), offsets(b)
        ev = Evaluator("cpu")
        groups = group_masks(*inputs(b)[:3])
        ev.update(pred, target, groups)
        dist = (pred - target).norm(dim=-1)[b["agent_mask"]].double()
        for horizon, row in ev.result()["All"]["horizons"].items():
            h = int(horizon)
            self.assertAlmostEqual(row["ADE_m"], dist[:, :h].mean().item(), places=7)
            self.assertAlmostEqual(row["FDE_m"], dist[:, h-1].mean().item(), places=7)

    @torch.no_grad()
    def test_causal_history_prefix(self):
        b = self.batch
        changed = dict(b, history=b["history"].clone())
        changed["history"][:, :, 4] += 12 * torch.randn_like(b["history"][:, :, 4])
        self.same(features(*inputs(b))[0][:, :, :4], features(*inputs(changed))[0][:, :, :4])
        for name in FAMILY[1:]:
            with self.subTest(model=name):
                model = self.models[name]
                _, a = model(*inputs(b), trace=True)
                _, c = model(*inputs(changed), trace=True)
                for k in ("hidden", "forget"):
                    self.same(a[k][:, :, :4], c[k][:, :, :4])
                self.assertGreater((a["hidden"][:, :, 4] - c["hidden"][:, :, 4]).abs().max().item(), 0.)

    @torch.no_grad()
    def test_mask_and_slot_permutation(self):
        b = self.batch
        active = b["agent_mask"]
        bad = dict(b, history=b["history"].clone(), agent_type=b["agent_type"].clone())
        bad["history"][~active] = torch.nan
        bad["agent_type"][~active] = 99
        perm = torch.randperm(active.shape[1])
        swapped = {key: v if key == "dt_sec" else v[:, perm] for key, v in b.items()}
        worst = 0.
        for name, model in self.models.items():
            with self.subTest(model=name):
                pred = model(*inputs(b))
                self.same(pred[active], model(*inputs(bad))[active], 1e-5)
                other = model(*inputs(swapped))[:, perm.argsort()]
                worst = max(worst, self.same(pred[active], other[active], 1e-5))
                self.assertEqual(pred[~active].abs().max().item(), 0.)
        pos = b["history"][:, :, -1]
        _, edges = interaction_geometry(pos, torch.zeros_like(pos), active)
        self.assertTrue(edges.any())
        self.assertFalse(edges.diagonal(dim1=1, dim2=2).any())
        self.assertFalse(edges[~active].any())
        self.assertFalse(edges.transpose(1, 2)[~active].any())
        self.assertTrue(((pos[:, :, None] - pos[:, None]).norm(dim=-1)[edges] <= 20).all())
        print("Max permutation error:", worst)

    def test_parameter_parity(self):
        counts = {k: count_params(m) for k, m in self.models.items()}
        print("Trainable parameters:", counts)
        self.assertEqual(counts["CV"], 0)
        for name in FAMILY[2:]:
            with self.subTest(model=name):
                self.assertLessEqual(abs(counts[name]/counts["HAD_LSTM"] - 1), .05)
                model = self.models[name]
                model.zero_grad(set_to_none=True)
                pred = model(*inputs(self.batch))
                pred[self.batch["agent_mask"]].square().mean().backward()
                for key, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, key)
                    self.assertTrue(p.grad.isfinite().all(), key)
                    self.assertGreater(p.grad.abs().max().item(), 0., key)


if __name__ == "__main__":
    unittest.main(verbosity=2)
