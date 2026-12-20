# Photo projection

Use a mesh in the pose and orientation of the photograph. DrakeMesh starts with the selected orthographic view, fits the opaque foreground bounds, and tests nearby angles against the reference silhouette. It tests visibility, projects the color, and creates a dedicated UV atlas with the map packed into the editable BLEND and embedded in GLB. The original mesh output remains available.

```sh
drakemesh submit --image photo.png --appearance projected --view all
drakemesh revise JOB_ID --appearance projected --texture-size 4096 --view front
drakemesh adopt shape.glb --appearance projected --photo-texture photo.png --projection-view front
drakemesh adopt shape.glb --appearance projected \
  --projection-photo front=front.png --projection-photo back=back.png \
  --texture-size 2048 --view front --view back
```

The default automatic direction is front for TripoSG and back for TripoSR. Use a preview to choose the correct axis with an imported asset. Labeled photo directions can be front, back, left, right, top or bottom. The agent can supply these as `photo_textures` or use a single `photo_texture` with `projection_view`. With `references` on a multiview generation job, the same set is used for the local bake unless texture photos are supplied separately. For an existing GLB, the default profile still reduces the mesh to 24,000 triangles. Use `--target-faces 0` to keep the original triangle count.

Use sharp images with matched exposures, little perspective distortion and a transparent background. Colab generation can reuse the model’s foreground mask with the higher-resolution source RGB. For a standalone texture on an imported GLB, use a transparent PNG or crop an opaque image closely around the subject. This is color projection. Reflections and shadows already present in the photograph remain in the base-color map. Roughness, metalness and normal maps need separate authoring. Highly oblique angles, deep gaps and fine detail can still differ from the source. A single photo uses a mirrored sample and a foreground color on hidden surfaces. Multiple photos blend their visible samples and use foreground color for gaps.

Use `--appearance clay` for shape only. The quality profile defaults to 4K projection. Blender reports the tested camera offsets and silhouette overlap. The overlap is a sampled comparison of outlines and does not measure color accuracy.

## Ruby Drake result

![Blender views of the projected Ruby Drake](assets/projected-views.png)

The earlier 2K color map was baked on the TripoSG reconstruction from the real T4 run. About 28% of the surface received direct color from the original single-view photo before mirrored fill. This is an area-weighted estimate based on visible mesh vertices and photo alpha. It is independent of the texture resolution and does not measure visual similarity. Two registered photographs were also tested on a fixture with independently colored front and back views.

[Download the 2K GLB](assets/ruby-projected.glb) or [download the 4K BLEND, GLB and base-color PNG](https://github.com/JoaquimLegal/DrakeMesh/releases/tag/v0.4.1).

The same dragon with automatic view fitting improved sampled silhouette overlap from 0.831 to 0.879 on the 100,000-triangle comparison mesh. The [updated demo](https://joaquimlegal.github.io/DrakeMesh/#photo-texture) shows an actual render.
