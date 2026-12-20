import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from colab3d import batch, cli, jobs, worker
from colab3d.catalog import plan
from colab3d.common import digest, verify_glb
from colab3d.transport import runner_bundle
from test_workflow import triangle_glb


class QualityTests(unittest.TestCase):
    def test_quality_default_and_overrides(self):
        args = vars(cli.parser().parse_args(["plan"]))
        self.assertEqual(cli.dispatch(args.pop("command"), args)["engine"]["id"], "triposg")
        self.assertEqual(plan(prompt_only=True)["engine"]["id"], "triposg")
        self.assertEqual(plan(engine="triposr")["engine"]["id"], "triposr")
        self.assertEqual(plan(device="cpu")["engine"]["id"], "triposr")
        color = plan(appearance="textured")
        self.assertEqual(color["engine"]["id"], "triposr")
        self.assertEqual(color["options"]["texture_resolution"], 2048)
        self.assertEqual(plan()["options"]["texture_resolution"], 4096)
        self.assertEqual(plan()["appearance"], "projected")
        self.assertEqual(batch.plan([{"image": "a.png"}, {"prompt": "b"}])["engines"], {"triposg": 2})
        with self.assertRaises(ValueError):
            plan(engine="triposg", appearance="textured")
        with self.assertRaises(ValueError):
            batch.plan([{"image": "a.png", "device": "cpu"}])
        with self.assertRaises(ValueError):
            jobs.submit(image="a.png", prompt="ignored")

    def test_mcp_defaults_and_configuration(self):
        try:
            from colab3d import server
        except ModuleNotFoundError as exc:
            if exc.name not in ("mcp", "typing_extensions"):
                raise
            self.skipTest("Install the mcp extra to test MCP defaults")
        self.assertEqual(server.plan_asset()["engine"]["id"], "triposg")
        with patch.object(jobs, "submit") as submit:
            server.submit_asset(prompt="red dragon")
            self.assertEqual(submit.call_args.kwargs["profile"], "quality")
            server.adopt_asset("file.glb", appearance="clay", scale=[1, 1, 2])
            self.assertEqual(submit.call_args.kwargs["scale"], [1, 1, 2])

    def test_runner_bytes_are_independent_of_time(self):
        with patch("time.time", return_value=1690000000):
            one = runner_bundle()
        with patch("time.time", return_value=1790000000):
            self.assertEqual(one, runner_bundle())

    def test_raw_hit_does_not_touch_colab(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"COLAB3D_STATE": temp}):
            image = Path(temp) / "source.png"
            Image.new("RGB", (10, 10)).save(image)
            first = jobs.submit(image=image, start=False)
            folder = jobs.directory(first["id"])
            raw = folder / "raw.glb"
            triangle_glb(raw)
            jobs.update(folder, status="completed", raw={"path": "raw.glb", "sha256": digest(raw)})
            second = jobs.submit(image=image, start=False, target_faces=8000)
            self.assertEqual(second["reused_raw_from"], first["id"])
            with patch.object(worker, "Colab") as runtime, patch.object(worker.blender, "finish", return_value=None):
                worker.run(second["id"], notify_completion=False)
                runtime.assert_not_called()
            self.assertEqual(jobs.status(second["id"])["status"], "completed")

    def test_glb_rejects_empty_geometry_and_external_data(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "in.glb"
            for primitives, images in [([], []), ([{"attributes": {"POSITION": 0}}], [{"uri": "../image.png"}])]:
                data = json.dumps({"meshes": [{"primitives": primitives}], "images": images}).encode()
                data += b" " * (-len(data) % 4)
                path.write_bytes(b"glTF\x02\0\0\0" + (20 + len(data)).to_bytes(4, "little")
                                 + len(data).to_bytes(4, "little") + b"JSON" + data)
                with self.assertRaises(ValueError):
                    verify_glb(path)
