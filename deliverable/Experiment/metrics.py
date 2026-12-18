import numpy as np
from vggt.utils.geometry import unproject_depth_map_to_point_map

from alignment import align_points


def score_prediction(prediction, target):
    # Keep the predictions on the same pixel grid as the ground truth.
    h = target["height"]
    w = target["width"]
    assert prediction["depth"].shape == (h, w)
    assert prediction["world_points"].shape == (h, w, 3)

    # use VGGT's provided unprojection utility
    depth_points = unproject_depth_map_to_point_map(
        prediction["depth"][None, ..., None],
        prediction["world_to_camera"][None],
        prediction["intrinsics"][None],
    )[0]

    columns, rows = target["pixels"].T
    depth = prediction["depth"][rows, columns]

    scores = []

    # group the outputs from the depth camera and point head which we evaluate on
    depth_output = ("depth_camera", depth_points)
    point_head = ("point_head", prediction["world_points"])
    point_maps = (depth_output, point_head)

    for output, point_map in point_maps:
        chosen_Source = point_map[rows, columns]
        chosen_Source = chosen_Source.astype(np.float64)

        # Mark any point with a non finite coord as invalid
        valid = []
        for point in chosen_Source:
            point_valid = True
            for coord in point:
                if not np.isfinite(coord):
                    point_valid = False
            valid.append(point_valid)

        valid = np.array(valid, dtype=bool)

        # If this is depth camera, get the valid depth.
        if output == "depth_camera":
            valid &= np.isfinite(depth) & (depth > 0)

        coverage = float(valid.mean())
        assert valid.all(), f"{output}: incomplete prediction coverage ({coverage:.6f})"

        transform_tgt = target["points"]
        transform = align_points(chosen_Source, transform_tgt)

        scale = float(np.linalg.norm(transform[:3, 0]))
        assert np.isfinite(transform).all() and scale > 0, "Invalid alignment transform or scale"

        # Measure the eror of the aligned points in cm, and compute the mask for shared visible surfaces.
        aligned = chosen_Source @ transform[:3, :3].T + transform[:3, 3]
        errors = np.linalg.norm(aligned - target["points"], axis=1)
        errors *= 100
        shared = target["sharedPoints"]
        
        row = {
            "output": output,
            "status": "ok",
            "targetPointCount": len(chosen_Source),
            "finitePointCount": int(valid.sum()),
            "coverage": coverage,
            "sharedTargetPointCount": int(shared.sum()),
            "pointMeanErrorCm": float(errors.mean()),
            "pointMedianErrorCm": float(np.median(errors)),
            "pointP90ErrorCm": float(np.percentile(errors, 90)),
            "sharedPointMeanErrorCm": float(errors[shared].mean()),
            "depthAbsoluteRelativeError": None,
            "depthDeltaBelow125": None,
            "alignmentTransform": transform.tolist(),
            "alignmentScale": scale,
        }
        # Compute AbsRel and the fraction of scaled depths within a factor of 1.25 of GT.
        if output == "depth_camera":
            transform_tgt_depth = target["depth"]
            ratios = scale * depth / transform_tgt_depth
            row["depthAbsoluteRelativeError"] = float(np.abs(ratios - 1).mean())
            row["depthDeltaBelow125"] = float((np.maximum(ratios, 1 / ratios) < 1.25).mean())
        scores.append(row)

    return scores
