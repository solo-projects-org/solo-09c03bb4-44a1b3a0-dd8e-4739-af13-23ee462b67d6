from __future__ import annotations

import io
from pathlib import Path
import unittest

from app.server import app

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


class FlaskWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_health_and_page(self):
        response = self.client.get("/healthz")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["ok"])

        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("双人播客".encode("utf-8"), page.data)

    def test_demo_sample_generates_tracks(self):
        response = self.client.post("/api/jobs/from-dataset", json={"name": "demo"})
        self.assertEqual(response.status_code, 201)
        state = response.get_json()
        self.assertTrue(state["all_determined"])
        self.assertEqual(state["ambiguous_indices"], [])
        self.assertEqual(state["orders"], [0, 0, 1, 1, 0, 1, 0, 0])
        self.assertTrue(state["audio_available"])
        self.assertEqual(len(state["track_urls"]), 2)

        track = self.client.get(state["track_urls"][0])
        self.assertEqual(track.status_code, 200)
        self.assertEqual(track.mimetype, "audio/wav")
        self.assertEqual(track.data[:4], b"RIFF")
        self.assertIn(b"WAVE", track.data[:12])

        block = self.client.get(state["block_urls"][0])
        self.assertEqual(block.status_code, 200)
        self.assertEqual(block.mimetype, "audio/wav")

    def test_ambiguous_sample_is_locked_until_manual_choice(self):
        response = self.client.post(
            "/api/jobs/from-dataset", json={"name": "tie-ambiguous"}
        )
        self.assertEqual(response.status_code, 201)
        state = response.get_json()
        self.assertFalse(state["all_determined"])
        self.assertIn(3, state["ambiguous_indices"])
        self.assertFalse(state["audio_available"])

        job_id = state["job_id"]
        locked = self.client.get(f"/api/jobs/{job_id}/track/0.wav")
        self.assertEqual(locked.status_code, 409)

        resolve = self.client.post(
            f"/api/jobs/{job_id}/resolve",
            json={"overrides": [0, None, None, 1, None, None]},
        )
        self.assertEqual(resolve.status_code, 200)
        resolved_state = resolve.get_json()
        self.assertTrue(resolved_state["all_determined"])
        self.assertEqual(resolved_state["overrides"][3], 1)
        self.assertTrue(resolved_state["audio_available"])

        track = self.client.get(f"/api/jobs/{job_id}/track/1.wav")
        self.assertEqual(track.status_code, 200)
        self.assertEqual(track.mimetype, "audio/wav")

    def test_manual_override_of_unique_block_recalculates(self):
        response = self.client.post("/api/jobs/from-dataset", json={"name": "demo"})
        job_id = response.get_json()["job_id"]
        resolved = self.client.post(
            f"/api/jobs/{job_id}/resolve",
            json={"overrides": [0, None, 0, None, None, None, None, None]},
        )
        self.assertEqual(resolved.status_code, 200)
        state = resolved.get_json()
        self.assertEqual(state["overrides"][2], 0)
        self.assertTrue(state["all_determined"])
        self.assertGreater(state["cost"], 0.0)
        self.assertTrue(state["audio_available"])

    def test_first_block_override_is_rejected(self):
        response = self.client.post("/api/jobs/from-dataset", json={"name": "demo"})
        job_id = response.get_json()["job_id"]
        bad = self.client.post(
            f"/api/jobs/{job_id}/resolve",
            json={"overrides": [1, None, None, None, None, None, None, None]},
        )
        self.assertEqual(bad.status_code, 400)

    def test_numbered_server_directory_workflow(self):
        response = self.client.post(
            "/api/jobs/from-directory", json={"path": str(SAMPLES / "demo")}
        )
        self.assertEqual(response.status_code, 201)
        state = response.get_json()
        self.assertTrue(state["all_determined"])
        self.assertEqual(state["n_blocks"], 8)

    def test_numbered_upload_workflow(self):
        demo_dir = SAMPLES / "demo"
        paths = sorted(demo_dir.glob("block_*.wav"))
        self.assertGreaterEqual(len(paths), 2)
        data = {
            "wavs": [(io.BytesIO(path.read_bytes()), path.name) for path in paths],
        }
        response = self.client.post(
            "/api/jobs/upload", data=data, content_type="multipart/form-data"
        )
        self.assertEqual(response.status_code, 201, response.data)
        state = response.get_json()
        self.assertEqual(state["n_blocks"], len(paths))
        self.assertTrue(state["all_determined"])

    def test_unknown_dataset_returns_400(self):
        response = self.client.post("/api/jobs/from-dataset", json={"name": "../etc"})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
