import argparse
import hashlib
from pathlib import Path
import numpy as np
from dataset import image_paths, load_cases, load_target, read_json, write_json

#run inference on VGGT
def run_inference(cases, dataset_root, part_root, checkpoint):
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    assert torch.cuda.is_available(), "Select a Colab GPU runtime"
    model = None

    #we split the inference compute into 4 sections so we can run in parallel across the team
    for case in cases:
        # set a unique destination based on the id for this run -> unique id per teammate
        destination = part_root / "cases" / case["id"] / "anchor_prediction.npz"

        dest_valid = True
        if not destination.exists():
            dest_valid = False

        #check if the prediction is already done before running inference
        if dest_valid:
            with np.load(destination) as saved:
                depth_of_saved = saved["depth"]
                expect_shape = (392, 518)
                assert depth_of_saved.shape == expect_shape

            print(f"{case['id']}: prediction already saved", flush=True)
            continue


        if model is None:
            model = VGGT()
            weights = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
            model.load_state_dict(weights)
            del weights
            model = model.to("cuda").eval()

        torch.manual_seed(0)
        np.random.seed(0)

        #load the inference images
        images = image_paths(dataset_root, case)
        images_for_inference = load_and_preprocess_images(images, mode="crop")
        expect_shape = (10, 3, 392, 518)
        assert tuple(images_for_inference.shape) == expect_shape, "Native pixel grid changed"

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            outputs = model(images_for_inference.to(device="cuda", dtype=torch.float32))
        extrinsics, intrinsics = pose_encoding_to_extri_intri(
            outputs["pose_enc"].float(), image_size_hw=(392, 518)
        )

        #collect inference results into final prediction
        prediction = {
            "depth": outputs["depth"][0, 0, ..., 0].detach().float().cpu().numpy(),
            "world_points": outputs["world_points"][0, 0].detach().float().cpu().numpy(),
            "world_to_camera": extrinsics[0, 0].detach().float().cpu().numpy(),
            "intrinsics": intrinsics[0, 0].detach().float().cpu().numpy(),
        }

        #save results
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".partial")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **prediction)
        temporary.replace(destination)
        print(f"{case['id']}: prediction saved to {destination}", flush=True)
        del images, images_for_inference, outputs, extrinsics, intrinsics
        torch.cuda.empty_cache()


def run_evaluation(cases, dataset_root, part_root):
    from metrics import score_prediction

#collect anchor ids and sort
    anchor_IDs = set()
    for case in cases:
        anchor_id = case["anchorId"]
        anchor_IDs.add(anchor_id)

    sorted_Anchor_Ids = sorted(anchor_IDs)

    for anchor_id in sorted_Anchor_Ids:

        #find the prediction results of a given anchor
        target = load_target(dataset_root, anchor_id, cases)
        for case in cases:
            if case["anchorId"] != anchor_id:
                continue
            folder = part_root / "cases" / case["id"]
            result_path = folder / "metrics.json"

            if result_path.exists():
                previous = read_json(result_path)["rows"]

                #determine if these predictions have already been evaluated, continue if so
                complete_scores = len(previous) == 2
                for row in previous:
                    row_ok = row["status"] == "ok"
                    has_tail_metrics = "pointMedianErrorCm" in row and "pointP90ErrorCm" in row
                    if not row_ok or not has_tail_metrics:
                        complete_scores = False
                if complete_scores:
                    print(f"{case['id']}: already evaluated", flush=True)
                    continue

            with np.load(folder / "anchor_prediction.npz") as saved:
                prediction = dict(saved)

            #score the prediction if it has not already been so 
            rows = score_prediction(prediction, target)
            for row in rows:
                row.update(
                    caseId=case["id"],
                    anchorId=anchor_id,
                    scene=case["scene"],
                    collection=case["collection"],
                    baselineMeters=case["baselineMeters"],
                )
            write_json(result_path, {"rows": rows})
            print(f"{case['id']}: evaluated", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--part", type=int, choices=range(1, 5), required=True)
    parser.add_argument("--stage", choices=("inference", "evaluation"), required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("/content/vggt_1b.pt"))
    parser.add_argument("--pilot", action="store_true", help="Run the first anchor's ten cases")
    args = parser.parse_args()
    cases = load_cases(args.dataset_root, args.part)
    expected_count = len(cases)

    #if this is the pilot, you are only evaluation a portion of the results from  the pilot inference
    if args.pilot:
        first_anchor = cases[0]["anchorId"]
        cases = [case for case in cases if case["anchorId"] == first_anchor]
    part_root = args.output_root / f"part_{args.part}_of_4"
    if args.stage == "inference":
        with args.checkpoint.open("rb") as handle:
            checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        settings = {
            "part": args.part,
            "datasetPlan": read_json(args.dataset_root / "dataset_manifest.json")["planId"],
            "checkpointSha256": checkpoint_hash,
            "vggtRevision": "a288dd0f14786c93483e45524328726ab7b1b4ce",
            "precision": "float16",
        }
        settings_path = part_root / "run_settings.json"
        if settings_path.exists():
            assert read_json(settings_path) == settings, "Use a new folder for different settings"
        write_json(settings_path, settings)
        run_inference(cases, args.dataset_root, part_root, args.checkpoint)
    else:
        run_evaluation(cases, args.dataset_root, part_root)
    progress = {"stage": args.stage, "completedCases": len(cases), "assignedCases": expected_count}
    progress["complete"] = len(cases) == expected_count
    write_json(part_root / f"{args.stage}_progress.json", progress)
    print(progress)
