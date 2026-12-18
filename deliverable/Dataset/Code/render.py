import argparse
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
from PIL import Image

from geometry import HABITAT_FROM_CV, camera_poses, reference_cloud, visibility
from habitat_scene import capture, dataset_config, simulator


def save_npz(path, **arrays):
    """NumPy's NPY format with the original deterministic ZIP compression level."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, array in arrays.items():
            with archive.open(name + ".npy", "w", force_zip64=True) as entry:
                np.lib.format.write_array(entry, array, allow_pickle=False)


def render_anchor(sim, anchor, plan, output):
    root = output / "Inputs" / anchor["id"]
    reference = root / "reference"
    (reference / "depth").mkdir(parents=True)
    rgb0, depth0, pose0 = capture(sim, np.array(anchor["sourceCameraToWorldHabitat"]))
    pose_cv = pose0 @ HABITAT_FROM_CV
    focal = plan["width"] / (2 * np.tan(np.deg2rad(anchor["renderSettings"]["horizontalFovDegrees"]) / 2))
    intrinsic = np.array([[focal, 0, (plan["width"] - 1) / 2],
                          [0, focal, (plan["height"] - 1) / 2], [0, 0, 1.]])
    save_npz(reference / "depth/00.npz", depth=depth0)
    save_npz(reference / "ground_truth.npz", **reference_cloud(rgb0, depth0, intrinsic, pose_cv))
    np.savez(reference / "camera.npz", intrinsics=intrinsic,
             camera_to_world_cv=pose_cv, world_to_camera_cv=np.linalg.inv(pose_cv))
    for index, baseline in enumerate(plan["baselineLevelsMeters"]):
        case = root / "sets" / f"set_{index:02d}"
        (case / "rgb").mkdir(parents=True)
        masks = []
        for frame, pose in enumerate(camera_poses(anchor, baseline)):
            rgb, depth, actual = (rgb0, depth0, pose0) if frame == 0 else capture(sim, pose)
            # Frame 00 is identical across conditions, so save one shared copy.
            if frame != 0 or index == 0:
                Image.fromarray(rgb).save(case / "rgb" / f"{frame:02d}.png", compress_level=1)
            masks.append(visibility(depth0, depth, intrinsic, pose_cv, actual @ HABITAT_FROM_CV))
        save_npz(case / "anchor_visibility.npz", masks=np.array(masks), shared_mask=np.logical_and.reduce(masks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Frozen plan and identity manifests; pixel/depth files are not read")
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1] / "Assets",
                        help="Prepared scene root; defaults to the bundled Assets directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for regenerated runtime inputs")
    parser.add_argument("--anchors", nargs="+", help="Optional anchor IDs for a small reproduction check")
    args = parser.parse_args()
    templates, workspace, output = args.templates.resolve(), args.workspace.resolve(), args.output.resolve()
    plan = json.loads((templates / "render_plan.json").read_text())
    output.mkdir()
    for name in ("render_plan.json", "dataset_manifest.json"):
        shutil.copy2(templates / name, output / name)
    for scene in plan["scenes"]:
        anchors = [a for a in plan["anchors"] if a["id"] in scene["anchorIds"]
                   and (args.anchors is None or a["id"] in args.anchors)]
        if anchors:
            with tempfile.TemporaryDirectory() as temporary:
                config = dataset_config(scene, workspace, Path(temporary))
                with simulator(config, anchors[0], plan["width"], plan["height"]) as sim:
                    for anchor in anchors:
                        render_anchor(sim, anchor, plan, output)
                        print("Rendered " + anchor["id"], flush=True)


if __name__ == "__main__":
    main()
