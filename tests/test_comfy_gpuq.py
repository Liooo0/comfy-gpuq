"""Offline unit tests for comfy-gpuq (model batching, node states, reconcile, client enqueue)."""

import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class TestComfyGpuq(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self._old_root = os.environ.get("GPUQ_ROOT")
        os.environ["GPUQ_ROOT"] = self._td.name
        import gpuq
        import gpuq_client
        self.gpuq = importlib.reload(gpuq)
        self.client = importlib.reload(gpuq_client)

    def tearDown(self):
        if self._old_root is None:
            os.environ.pop("GPUQ_ROOT", None)
        else:
            os.environ["GPUQ_ROOT"] = self._old_root
        self._td.cleanup()

    def test_guess_model_from_comfy_workflow(self):
        wf = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux1-dev-fp8.safetensors"}},
            "2": {"class_type": "KSampler", "inputs": {"steps": 20}},
        }
        model = self.gpuq.guess_model(wf)
        self.assertIn("flux1-dev-fp8", model)

    def test_node_state_transitions_and_validation(self):
        self.gpuq.hosts()
        self.gpuq.set_node_state("gpu-local", "draining", reason="maintenance", requeue=False)
        st = self.gpuq.read_node_states()["gpu-local"]
        self.assertEqual(st["state"], "draining")
        self.assertEqual(st["reason"], "maintenance")

        self.gpuq.set_node_state("gpu-local", "active", reason="back_online", requeue=False)
        self.assertEqual(self.gpuq.read_node_states()["gpu-local"]["state"], "active")

        with self.assertRaises(ValueError):
            self.gpuq.set_node_state("gpu-local", "invalid_state", requeue=False)

    def test_client_submit_only_writes_clean_pending_job(self):
        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl_base.safetensors"}},
            "_meta_note": "non-node metadata should be stripped",
        }
        with mock.patch.object(self.gpuq, "ensure_worker") as m_worker:
            jid = self.client.submit_only(
                host="gpu-local", workflow=wf, out_dir=self._td.name, name="shot01", by="test-suite"
            )
            m_worker.assert_called_once_with("gpu-local")

        pending_path = Path(self._td.name) / "gpu-local" / "pending" / f"{jid}.json"
        self.assertTrue(pending_path.exists())
        job = json.loads(pending_path.read_text(encoding="utf-8"))
        self.assertEqual(job["name"], "shot01")
        self.assertIn("1", job["workflow"])
        self.assertNotIn("_meta_note", job["workflow"])

    def test_reconcile_game_mode_pauses_and_conflict_alerts_once(self):
        self.gpuq.hosts()
        self.gpuq.set_node_state("gpu-local", "active", reason="init", requeue=False)
        alerts = []

        # 1) game_mode=True -> pauses active node; 1st conflict hit does not alert yet
        self.gpuq.reconcile_once(
            overview_fetcher=lambda: {"nodes": {"gpu-local": {"game_mode": True, "engine_mode": "conflict"}}},
            push_fn=lambda title, body: (alerts.append((title, body)) or (True, "ok")),
        )
        self.assertEqual(self.gpuq.read_node_states()["gpu-local"]["state"], "paused")
        self.assertEqual(len(alerts), 0)

        # 2) 2nd consecutive conflict hit -> alerts once
        self.gpuq.reconcile_once(
            overview_fetcher=lambda: {"nodes": {"gpu-local": {"game_mode": True, "engine_mode": "conflict"}}},
            push_fn=lambda title, body: (alerts.append((title, body)) or (True, "ok")),
        )
        self.assertEqual(len(alerts), 1)

        # 3) 3rd consecutive conflict hit -> deduplicated, no spam
        self.gpuq.reconcile_once(
            overview_fetcher=lambda: {"nodes": {"gpu-local": {"game_mode": True, "engine_mode": "conflict"}}},
            push_fn=lambda title, body: (alerts.append((title, body)) or (True, "ok")),
        )
        self.assertEqual(len(alerts), 1)


if __name__ == "__main__":
    unittest.main()
