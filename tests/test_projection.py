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

    def test_projected_job_keeps_high_resolution_colors_under_inferred_alpha(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"COLAB3D_STATE": folder}):
            image = Path(folder) / "input.png"
            Image.new("RGB", (1600, 18), (190, 80, 64)).save(image)
            state = jobs.submit(image=str(image), start=False)
            job = jobs.directory(state["id"])
            request = read_json(job / "request.json")
            self.assertEqual(request["options"]["appearance"], "projected")
            self.assertEqual(request["options"]["texture_resolution"], 4096)
            self.assertTrue(request["allocate"])
            foreground = Image.new("RGBA", (800, 9), (15, 22, 73, 255))
            foreground.paste((20, 20, 20, 0), (0, 0, 200, 9))
            foreground.save(job / "foreground.png")
            path = worker.projection_photos(job, request)["front"]
            with Image.open(path) as reference:
                self.assertEqual(reference.size, (1600, 18))
                self.assertEqual(reference.getpixel((0, 0)), (190, 80, 64, 0))
                self.assertEqual(reference.getpixel((1599, 17)), (190, 80, 64, 255))

    def test_adopt_needs_an_input_photo(self):
        with self.assertRaisesRegex(ValueError, "projection photo"):
            jobs.submit(existing_asset="placeholder.glb", appearance="projected", start=False)
