
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
ASSIGNMENTS = Path(__file__).parent / "Inputs/FullExperiment/assignments.json"

def read_json(path):
    return json.loads(Path(path).read_text())

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_cases(dataset_root, part):
    manifest = read_json(Path(dataset_root) / "dataset_manifest.json")
    assignments = read_json(ASSIGNMENTS)
    assert manifest["planId"] == assignments["planId"]
    selected = assignments["parts"][str(part)]["caseIds"]
    cases = {case["id"]: case for case in manifest["cases"]}
    return [cases[case_id] for case_id in selected]


def image_paths(dataset_root, case):
    folder = Path(dataset_root) / case["path"] / "rgb"
    paths = [str(folder / f"{index:02}.png") for index in range(10)]
    # All ten conditions reuse the exact same anchor image.
    anchor_image = Path(dataset_root) / "Inputs" / case["anchorId"] / "sets/set_00/rgb/00.png"
    paths[0] = str(anchor_image)
    return paths


def load_target(dataset_root, anchor_id, cases):
    root = Path(dataset_root)
    reference = root / "Inputs" / anchor_id / "reference"
    with np.load(reference / "ground_truth.npz") as data:
        points = data["points_world"].astype(np.float64)
        pixels = data["pixel_uv"].astype(np.int64)
    with np.load(reference / "camera.npz") as data:
        pose = data["world_to_camera_cv"].astype(np.float64)
    with np.load(reference / "depth/00.npz") as data:
        depth = data["depth"].astype(np.float64)

    anchor_cases = [case for case in cases if case["anchorId"] == anchor_id]
    assert len(anchor_cases) == 10
    masks = []
    for case in anchor_cases:
        with np.load(root / case["path"] / "anchor_visibility.npz") as data:
            masks.append(data["shared_mask"].astype(bool))
    common_grid = np.logical_and.reduce(masks)
    columns, rows = pixels.T
    shared = (columns % 8 == 0) & (rows % 8 == 0)
    shared &= common_grid[rows // 8, columns // 8]
    assert shared.any(), f"No shared target points: {anchor_id}"
    return {
        "points": points @ pose[:3, :3].T + pose[:3, 3],
        "pixels": pixels,
        "depth": depth[rows, columns],
        "sharedPoints": shared,
        "height": depth.shape[0],
        "width": depth.shape[1],
    }


def prepare_data(source, destination, part):
    cases = load_cases(source, part)
    for anchor_id in sorted({case["anchorId"] for case in cases}):
        relative = Path("Inputs") / anchor_id
        shutil.copytree(source / relative, destination / relative, dirs_exist_ok=True)
        print(f"Copied {anchor_id}", flush=True)
    # Copy the manifest last so an interrupted copy can simply be rerun.
    shutil.copyfile(source / "dataset_manifest.json", destination / "dataset_manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--part", type=int, choices=range(1, 5), required=True)
    args = parser.parse_args()
    prepare_data(args.source, args.destination, args.part)
