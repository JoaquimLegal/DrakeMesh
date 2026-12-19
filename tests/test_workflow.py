import json
import os
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from colab3d import jobs, notebook
from colab3d.catalog import plan
from colab3d.common import digest, verify_glb
from colab3d.transport import Colab


def triangle_glb(path):
    document = json.dumps({"asset": {"version": "2.0"}, "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]}).encode()
    document += b" " * (-len(document) % 4)
    path.write_bytes(b"glTF\x02\x00\x00\x00" + (20 + len(document)).to_bytes(4, "little")
                     + len(document).to_bytes(4, "little") + b"JSON" + document)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.path = Path(self.workspace.name)
        env = patch.dict(os.environ, {"COLAB3D_STATE": str(self.path / "state"), "COLAB3D_NOTIFY": "0"})
        env.start()
        self.addCleanup(env.stop)

    def test_cli_status_missing_returns_success_code(self):
        with patch.object(Colab, "command", return_value=subprocess.CompletedProcess(
                [], 0, "[colab] Session 't4-job' not found.\n", "")):
            self.assertIsNone(Colab("t4-job").status())

    def test_profile_terms_and_geometry(self):
        self.assertEqual(plan("low-poly")["options"]["target_faces"], 4000)
        self.assertEqual(plan("realistic")["engine"]["appearance"], "geometry")
        with self.assertRaisesRegex(ValueError, "requires acceptance of"):
            plan("textured")
        self.assertEqual(plan("textured", accept_model_terms=True)["engine"]["id"], "stable-fast-3d")

    def test_glb_rejects_truncation(self):
        path = self.path / "asset.glb"
        triangle_glb(path)
        verify_glb(path)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            verify_glb(path)

    def test_revision_preserves_the_original_asset_and_records_editability(self):
        raw = self.path / "parent.glb"
        triangle_glb(raw)
        with patch.object(jobs, "spawn"):
            parent = jobs.submit(existing_asset=str(raw))
            job = jobs.directory(parent["id"])
            data = {"path": "raw.glb", "sha256": digest(job / "raw.glb")}
            jobs.update(job, raw=data, artifact=data, status="completed", stage="ready")
            child = jobs.revise(parent["id"], appearance="clay", scale=[1, 1, 1.12])
        query = json.loads((jobs.directory(child["id"]) / "request.json").read_text())
        self.assertIn("blend", query["formats"])
        self.assertEqual(query["parent_job"], parent["id"])
        self.assertEqual(query["options"]["appearance"], "clay")
        self.assertEqual(query["options"]["transforms"]["scale"], [1, 1, 1.12])
        self.assertEqual(digest(jobs.artifact(parent["id"], "raw")), data["sha256"])

    def test_notebook_handoff_requires_the_same_request(self):
        image = self.path / "reference.png"
        Image.new("RGB", (32, 24), "red").save(image)
        submitted = jobs.submit(image=str(image), backend="notebook", views=["top"])
        self.assertEqual(submitted["status"], "waiting_notebook")
        path = jobs.directory(submitted["id"])
        document = json.loads(Path(submitted["notebook"]).read_text())
        for cell in document["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "DrakeMesh.ipynb", "exec")

        asset = self.path / "asset.glb"
        triangle_glb(asset)
        result = self.path / "result.zip"
        manifest = {"status": "completed", "request_sha256": "wrong", "sha256": digest(asset),
                    "reference_sha256": digest(path / "input.png")}

        def pack():
            with zipfile.ZipFile(result, "w") as archive:
                archive.write(asset, "asset.glb")
                archive.write(path / "input.png", "input.png")
                archive.writestr("remote.json", json.dumps(manifest))

        pack()
        with self.assertRaisesRegex(ValueError, "does not match"):
            notebook.collect(submitted["id"], result)
        self.assertFalse((path / "raw.glb").exists())
        manifest["request_sha256"] = digest(path / "request.json")
        pack()
        with patch.object(notebook, "spawn") as start:
            finished = notebook.collect(submitted["id"], result)
        start.assert_called_once_with(path)
        self.assertEqual(finished["status"], "queued")
        self.assertEqual(digest(path / "raw.glb"), digest(asset))


if __name__ == "__main__":
    unittest.main()
