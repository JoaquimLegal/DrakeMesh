import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from colab3d import batch, jobs, worker
from colab3d.catalog import plan
from colab3d.common import read_json
from test_workflow import triangle_glb


class ProjectionTests(unittest.TestCase):
    def test_planning_keeps_shape_engine_for_photo_color(self):
        result = plan(appearance="projected", texture_size=4096)
        self.assertEqual(result["engine"]["id"], "triposg")
        self.assertEqual(result["options"]["texture_resolution"], 4096)
        with self.assertRaises(ValueError):
            plan(appearance="projected", material_image="atlas.png")

    def test_explicit_photos_stay_local_and_are_checked(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"COLAB3D_STATE": folder}):
            cube, photo = Path(folder) / "mesh.glb", Path(folder) / "photo.png"
            triangle_glb(cube)
            Image.new("RGBA", (16, 16), (200, 10, 20, 255)).save(photo)
            item = {"existing_asset": str(cube), "appearance": "projected", "photo_textures": {"back": str(photo)}}
            planned = batch.plan([item], backend="asset")
            self.assertEqual(planned["warm_gpu_seconds"], [0, 0])
            state = jobs.submit(**item, start=False)
            job = jobs.directory(state["id"])
            request = read_json(job / "request.json")
            self.assertFalse(request["allocate"])
            self.assertEqual(worker.projection_photos(job, request), {"back": str(job / "photo-back.png")})
            (job / "photo-back.png").write_text("modified")
            with self.assertRaisesRegex(ValueError, "modified"):
                worker.projection_photos(job, request)

    def test_adopt_needs_an_input_photo(self):
        with self.assertRaisesRegex(ValueError, "projection photo"):
            jobs.submit(existing_asset="placeholder.glb", appearance="projected", start=False)
