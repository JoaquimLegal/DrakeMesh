import json
import os
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from colab3d import accounts, batch, jobs
from colab3d.catalog import plan
from colab3d.common import digest, read_json
from colab3d.transport import Colab, ColabError
from test_workflow import triangle_glb


class BatchProfileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.dict(os.environ, {"COLAB3D_STATE": str(self.root / "state"), "COLAB3D_NOTIFY": "0"})
        env.start()
        self.addCleanup(env.stop)
        self.image = self.root / "reference.png"
        Image.new("RGB", (48, 36), "blue").save(self.image)

    def test_named_profiles_isolate_sessions_and_leave_credentials_external(self):
        configs = [self.root / "studio.json", self.root / "personal.json"]
        for path in configs:
            path.write_text('{"dummy":"credential"}')
            self.assertEqual(accounts.add(path.stem, path)["auth"], "adc")
        first = Colab("same", "studio")
        second = Colab("same", "personal")
        self.assertNotEqual(first.prefix, second.prefix)
        self.assertEqual(first.env["GOOGLE_APPLICATION_CREDENTIALS"], str(configs[0]))
        self.assertEqual(second.env["GOOGLE_APPLICATION_CREDENTIALS"], str(configs[1]))
        self.assertNotIn("credential", json.dumps(accounts.list_profiles()))
        self.assertNotIn("credential", (accounts.path("studio") / "profile.json").read_text())

    def test_colab_defaults_to_t4_and_reuses_a_named_session(self):
        items = [{"image": str(self.image)}]
        self.assertTrue(batch.plan(items)["allocate"])
        self.assertFalse(batch.plan(items, session="shared")["allocate"])
        with self.assertRaisesRegex(ValueError, "supply an existing"):
            batch.plan(items, allocate=False)
        with patch.object(jobs, "spawn"):
            own = jobs.submit(image=str(self.image))
            shared = jobs.submit(image=str(self.image), session="shared")
        own_request = read_json(jobs.directory(own["id"]) / "request.json")
        shared_request = read_json(jobs.directory(shared["id"]) / "request.json")
        self.assertTrue(own_request["allocate"])
        self.assertTrue(own_request["session"].startswith("colab3d-"))
        self.assertFalse(shared_request["allocate"])
        self.assertEqual(shared_request["session"], "shared")

    def test_quota_pauses_batch_without_switching_accounts(self):
        with patch.object(batch, "spawn"):
            state = batch.submit([{"image": str(self.image)}])
        with patch.object(Colab, "status", return_value=None), patch.object(Colab, "command") as command:
            command.side_effect = [ColabError("new", 1, "GPU quota exceeded."),
                                   subprocess.CompletedProcess([], 0)]
            batch.run(state["id"])
        data = batch.status(state["id"])
        self.assertEqual(data["status"], "paused")
        self.assertEqual(data["error_kind"], "capacity")
        self.assertEqual(data["counts"], {"queued": 1})
        self.assertEqual([call.args[0] for call in command.call_args_list], ["new", "stop"])
        self.assertEqual(command.call_args_list[0].args, ("new", "--gpu", "T4"))

    def test_failed_submission_removes_prepared_items(self):
        with patch.object(batch, "spawn") as start:
            with self.assertRaisesRegex(ValueError, "Image missing"):
                batch.submit([{"image": str(self.image)}, {"image": str(self.root / "missing.png")}],
                             backend="local")
        start.assert_not_called()
        self.assertFalse(list((jobs.root() / "jobs").iterdir()))
        self.assertFalse(list((jobs.root() / "batches").iterdir()))

    def test_multiview_notebook_batch_uses_single_package(self):
        references = {"front": str(self.image), "back": str(self.image)}
        with self.assertRaisesRegex(ValueError, "requires acceptance of"):
            plan(multiview=True)
        state = batch.submit([{"references": references, "accept_model_terms": True},
                              {"image": str(self.image)}], backend="notebook")
        one, two = state["items"]
        self.assertEqual(state["status"], "waiting_notebook")
        with zipfile.ZipFile(state["request_archive"]) as archive:
            self.assertIn(f"{one}/back.png", archive.namelist())
            self.assertIn(f"{two}/input.png", archive.namelist())
        for cell in read_json(Path(state["notebook"]))["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "DrakeMesh-Batch.ipynb", "exec")
        first = jobs.directory(one)
        request = read_json(first / "request.json")
        self.assertEqual(request["engine"], "hunyuan-2-mv-turbo")
        self.assertEqual(request["view_sha256"]["front"], digest(first / "front.png"))
        asset = self.root / "asset.glb"
        triangle_glb(asset)
        inner = self.root / f"{one}-result.zip"
        with zipfile.ZipFile(inner, "w") as archive:
            archive.write(asset, "asset.glb")
            archive.write(first / "input.png", "input.png")
            archive.writestr("remote.json", json.dumps({"status": "completed",
                "sha256": digest(asset), "request_sha256": digest(first / "request.json"),
                "reference_sha256": digest(first / "input.png")}))
        outer = self.root / "batch-result.zip"
        with zipfile.ZipFile(outer, "w") as archive:
            archive.write(inner, inner.name)
            archive.writestr("batch-report.json", json.dumps({two: "test runtime unavailable"}))
        with patch("colab3d.notebook.spawn") as start:
            result = batch.collect(state["id"], outer)
        start.assert_called_once_with(first)
        self.assertEqual(result["counts"], {"queued": 1, "waiting_notebook": 1})
        self.assertEqual(result["notebook_failed"], 1)

    def test_raw_cache_reuses_inference_for_a_different_export(self):
        with patch.object(jobs, "spawn"):
            a = jobs.submit(image=str(self.image), backend="local")
            path = jobs.directory(a["id"])
            raw = path / "raw.glb"
            triangle_glb(raw)
            jobs.update(path, status="completed", stage="ready",
                        raw={"path": "raw.glb", "sha256": digest(raw)})
            b = jobs.submit(image=str(self.image), backend="local", formats=["fbx"], target_faces=5000)
        self.assertEqual(b["reused_raw_from"], a["id"])
        self.assertEqual(digest(jobs.directory(b["id"]) / "raw.glb"), digest(raw))


if __name__ == "__main__":
    unittest.main()
