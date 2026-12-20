import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from colab3d import batch, cli, jobs
from colab3d.catalog import plan
from colab3d.common import digest, read_json
from colab3d.clients import configuration
from test_workflow import triangle_glb


class MaterialTests(unittest.TestCase):
    def test_texture_routes_keep_quality_and_validate_appearance(self):
        result = plan(appearance="projected", surface_maps="deepbump", detail_size=512, texture_fallback="existing")
        self.assertEqual(result["engine"]["id"], "triposg")
        self.assertEqual(result["options"]["surface_maps"], "deepbump")
        self.assertEqual(result["options"]["detail_size"], 512)
        with self.assertRaisesRegex(ValueError, "projected"):
            plan(appearance="clay", surface_maps="deepbump")
        with self.assertRaisesRegex(ValueError, "texture-mesh"):
            plan(engine="mv-adapter")
        details = batch.plan([{"image": "photo.png", "appearance": "projected", "surface_maps": "deepbump"}], detail=True)
        self.assertEqual(details["items"][0]["options"]["surface_maps"], "deepbump")

    def test_texture_mesh_preserves_input_and_queues_a_distinct_engine(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"COLAB3D_STATE": folder}):
            mesh, photo = Path(folder) / "mesh.glb", Path(folder) / "color.png"
            triangle_glb(mesh)
            Image.new("RGB", (16, 16), "red").save(photo)
            with self.assertRaisesRegex(ValueError, "terms"):
                jobs.texture_mesh(str(mesh), str(photo))
            with patch.object(jobs, "spawn") as spawn:
                state = jobs.texture_mesh(str(mesh), str(photo), accept_model_terms=True)
                spawn.assert_called_once()
            job = jobs.directory(state["id"])
            request = read_json(job / "request.json")
            self.assertEqual(request["engine"], "mv-adapter")
            self.assertTrue(request["allocate"])
            self.assertTrue((job / "input.png").is_file())
            self.assertEqual(request["source_mesh_sha256"], digest(job / "mesh.glb"))
            self.assertEqual(digest(mesh), digest(job / "mesh.glb"))
            self.assertFalse((job / "raw.glb").exists())
            self.assertEqual(request["options"]["texture_fallback"], "existing")

    def test_portable_client_config_pins_a_version(self):
        with patch("colab3d.clients.package_version", return_value="0.5.0"):
            vscode = configuration("vscode", portable=True)["servers"]["drakemesh"]
            self.assertEqual(vscode["command"], "uvx")
            self.assertTrue(vscode["args"][1].endswith("@v0.5.0"))
            self.assertEqual(vscode["args"][-1], "drakemesh-mcp")
        args = vars(cli.parser().parse_args(["agent-config", "stdio"]))
        self.assertFalse(args["portable"])
