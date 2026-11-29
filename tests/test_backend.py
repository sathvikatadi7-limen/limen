"""Unit tests for the LIMEN app backend (stdlib unittest; no pytest needed).

Run from limen_app root:
  .venv\\Scripts\\python.exe -X utf8 -m unittest discover -s tests -v
"""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import aggregators, client as client_mod, dataset, model as model_mod
from backend.partitioning import dirichlet_partition


def _raw_frames(n_train=600, n_test=200, seed=0):
    rng = np.random.default_rng(seed)
    def make(n):
        cats = rng.choice(["Normal", "DoS", "Exploits"], size=n, p=[0.6, 0.25, 0.15])
        return pd.DataFrame({
            "id": np.arange(n),
            "dur": rng.exponential(1.0, n),
            "spkts": rng.integers(1, 100, n),
            "sbytes": rng.integers(100, 100000, n),
            "proto": rng.choice(["tcp", "udp", "unas"], n),
            "service": rng.choice(["-", "http", "dns"], n),
            "state": rng.choice(["FIN", "INT", "CON"], n),
            "attack_cat": cats,
            "label": (cats != "Normal").astype(int),
        })
    return make(n_train), make(n_test)


class TestPreprocessing(unittest.TestCase):
    def test_shapes_and_labels(self):
        tr, te = _raw_frames()
        out = dataset.preprocess_frames(tr, te, target="label")
        self.assertEqual(out["X_train"].shape[0], len(tr))
        self.assertEqual(out["X_train"].shape[1], out["X_test"].shape[1])
        self.assertEqual(out["class_names"], ["normal", "attack"])
        self.assertTrue(np.isfinite(out["X_train"]).all())

    def test_multiclass_target(self):
        tr, te = _raw_frames()
        out = dataset.preprocess_frames(tr, te, target="attack_cat")
        self.assertEqual(len(out["class_names"]), 3)
        self.assertEqual(set(out["y_train"].tolist()), {0, 1, 2})

    def test_unknown_category_maps_to_other(self):
        tr, te = _raw_frames()
        te.loc[0, "proto"] = "never_seen_proto"
        out = dataset.preprocess_frames(tr, te, target="label")
        self.assertTrue(np.isfinite(out["X_test"]).all())


class TestPartitioning(unittest.TestCase):
    def test_coverage_disjoint_deterministic(self):
        y = np.repeat(np.arange(5), 400)
        a = dirichlet_partition(y, 5, alpha=0.1, seed=7)
        b = dirichlet_partition(y, 5, alpha=0.1, seed=7)
        merged = np.concatenate(a)
        self.assertEqual(len(merged), len(y))
        np.testing.assert_array_equal(np.sort(merged), np.arange(len(y)))
        for pa, pb in zip(a, b):
            np.testing.assert_array_equal(pa, pb)


class TestAggregators(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.base = model_mod.create_model(num_features=8, num_classes=3)
        self.template = self.base.state_dict()

    def _clients(self, n=6, noise=0.01):
        rng = np.random.default_rng(1)
        sds = []
        for _ in range(n):
            sd = copy.deepcopy(self.template)
            for k in sd:
                sd[k] = sd[k] + torch.tensor(
                    rng.normal(0, noise, sd[k].shape), dtype=sd[k].dtype)
            sds.append(sd)
        return sds

    def test_fedavg_uniform(self):
        sds = self._clients(3)
        agg = aggregators.fed_average(sds)
        for k in agg:
            expected = torch.stack([sd[k].float() for sd in sds]).mean(0)
            self.assertTrue(torch.allclose(agg[k], expected, atol=1e-6))

    def test_fedavg_weighted(self):
        sds = self._clients(2)
        agg = aggregators.fed_average(sds, sizes=[100, 300])
        for k in agg:
            expected = 0.25 * sds[0][k].float() + 0.75 * sds[1][k].float()
            self.assertTrue(torch.allclose(agg[k], expected, atol=1e-6))

    def test_krum_rejects_outlier(self):
        sds = self._clients(6)
        for k in sds[5]:
            sds[5][k] = sds[5][k] + 100.0
        agg = aggregators.krum(sds, num_malicious=1)
        for k in agg:
            self.assertFalse(torch.allclose(agg[k], sds[5][k]))

    def test_trimmed_mean_resists_extremes(self):
        sds = self._clients(10, noise=0.0)
        for k in sds[0]:
            sds[0][k] = sds[0][k] + 1e6
        for k in sds[9]:
            sds[9][k] = sds[9][k] - 1e6
        agg = aggregators.trimmed_mean(sds, trim_ratio=0.2)
        for k in agg:
            self.assertTrue(torch.allclose(agg[k], self.template[k].float(), atol=1e-5))

    def test_lca_solve_downweights_damaging_client(self):
        rng = np.random.default_rng(2)
        deltas = rng.normal(0, 0.001, size=(10, 40))
        probe = np.zeros((1, 40)); probe[0, 0] = 1.0
        deltas[4, 0] = 5.0
        out = aggregators._lca_solve(deltas, probe, np.full(10, 1000.0))
        self.assertTrue(out["solver_success"])
        self.assertAlmostEqual(out["weights"].sum(), 1.0, places=6)
        self.assertLess(out["weights"][4], 0.1 - 1e-3)
        after = out["weights"] @ out["damage"]
        self.assertLessEqual(after[0], out["tau"][0] + out["slacks"][0] + 1e-6)

    def test_lca_solve_benign_stays_near_fedavg(self):
        rng = np.random.default_rng(3)
        deltas = rng.normal(0, 0.01, size=(8, 30))
        probes = rng.normal(0, 0.01, size=(3, 30))
        out = aggregators._lca_solve(deltas, probes, np.full(8, 500.0))
        self.assertTrue(out["solver_success"])
        self.assertLess(np.linalg.norm(out["weights"] - 1 / 8), 0.2)

    def test_lca_end_to_end_shapes(self):
        sds = self._clients(5)
        rng = np.random.default_rng(4)
        X = torch.tensor(rng.normal(0, 1, (120, 1, 8)), dtype=torch.float32)
        y = torch.tensor(np.repeat(np.arange(3), 40))
        loader = DataLoader(TensorDataset(X, y), batch_size=32)
        agg, info = aggregators.limen_aggregation_with_info(
            sds, loader, model_mod.create_model, num_features=8, num_classes=3)
        self.assertEqual(set(agg.keys()), set(self.template.keys()))
        for k in agg:
            self.assertEqual(agg[k].shape, self.template[k].shape)
            self.assertTrue(torch.isfinite(agg[k]).all())
        self.assertEqual(len(info["weights"]), 5)
        self.assertTrue(info["solver_success"])


class TestClientTraining(unittest.TestCase):
    def test_train_local_arrays_runs_and_finite(self):
        rng = np.random.default_rng(5)
        X = rng.normal(0, 1, (200, 8)).astype(np.float32)
        y = (X[:, 0] > 0).astype(np.int64)
        net = model_mod.create_model(num_features=8, num_classes=2)
        sd, m = client_mod.train_local_arrays(
            net, X, y, np.arange(200), epochs=1, batch_size=64,
            sample_cap=128, seed=1)
        self.assertEqual(m["n_samples"], 128)
        self.assertTrue(np.isfinite(m["final_loss"]))
        self.assertTrue(all(torch.isfinite(v).all() for v in sd.values()))

    def test_proximal_path_runs(self):
        rng = np.random.default_rng(6)
        X = rng.normal(0, 1, (100, 8)).astype(np.float32)
        y = np.zeros(100, dtype=np.int64)
        net = model_mod.create_model(num_features=8, num_classes=2)
        _, m = client_mod.train_local_arrays(
            net, X, y, np.arange(100), epochs=1, prox_mu=0.01, seed=2)
        self.assertTrue(np.isfinite(m["final_loss"]))

    def test_df_to_tensor_shape(self):
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0], "label": [0, 1]})
        X, y = client_mod.df_to_tensor(df)
        self.assertEqual(tuple(X.shape), (2, 1, 2))
        self.assertEqual(tuple(y.shape), (2,))


if __name__ == "__main__":
    unittest.main()