"""Merge case scores, average anchors equally, and draw the three-panel Figure 1."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from dataset import ASSIGNMENTS, read_json, write_json

METRICS = [
    "pointMeanErrorCm", "coverage", "sharedPointMeanErrorCm",
    "pointMedianErrorCm", "pointP90ErrorCm",
    "depthAbsoluteRelativeError", "depthDeltaBelow125", "pairedImprovementVsRotationCm",
]


def write_report(part_roots, output_root, allow_partial=False):
    rows = []
    for root in part_roots:
        for path in sorted((Path(root) / "cases").glob("*/metrics.json")):
            rows.extend(read_json(path)["rows"])
    assert rows, "Run CPU evaluation before generating reports"
    frame = pd.DataFrame(rows).sort_values(["anchorId", "baselineMeters", "output"])
    # Select the paper's metrics, including when reading old, larger score files.
    columns = [
        "caseId", "anchorId", "scene", "collection", "output", "status",
        "baselineMeters", "targetPointCount", "finitePointCount", "coverage",
        "sharedTargetPointCount", "pointMeanErrorCm", "sharedPointMeanErrorCm",
        "pointMedianErrorCm", "pointP90ErrorCm",
        "depthAbsoluteRelativeError", "depthDeltaBelow125", "alignmentScale", "alignmentTransform",
    ]
    frame = frame[columns]
    assert not frame.duplicated(["caseId", "output"]).any(), "Duplicate case/output"
    assert not frame.duplicated(["anchorId", "baselineMeters", "output"]).any()
    assert set(frame["output"]) == {"depth_camera", "point_head"}
    assert frame.groupby("caseId").size().eq(2).all(), "Each case needs both heads"
    assignments = read_json(ASSIGNMENTS)
    expected = set()
    for part in assignments["parts"].values():
        expected.update(part["caseIds"])
    available = set(frame["caseId"])
    assert available <= expected, "Unknown case IDs"
    missing = sorted(expected - available)
    failed = int((frame["status"] != "ok").sum())
    complete = not missing and failed == 0
    if not allow_partial:
        assert complete, "Supply all four evaluated parts, or use --allow-partial"

    rotation = frame[frame["baselineMeters"] == 0]
    rotation = rotation.set_index(["anchorId", "output"])["pointMeanErrorCm"]
    frame = frame.join(rotation.rename("rotationErrorCm"), on=["anchorId", "output"])
    frame["pairedImprovementVsRotationCm"] = frame["rotationErrorCm"] - frame["pointMeanErrorCm"]
    frame = frame.drop(columns="rotationErrorCm")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    frame.to_json(output_root / "metrics.json", orient="records", indent=2, double_precision=15)
    frame.drop(columns="alignmentTransform").to_csv(output_root / "metrics.csv", index=False)
    paired_columns = ["caseId", "anchorId", "scene", "collection", "baselineMeters",
                      "output", "pointMeanErrorCm", "pairedImprovementVsRotationCm"]
    frame[paired_columns].to_csv(output_root / "anchor_paired_changes.csv", index=False)

    # Each row is one anchor/head/condition, so these means give each anchor one vote.
    frame["isComplete"] = frame["status"] == "ok"
    groups = frame.groupby(["output", "baselineMeters"])
    summary = groups[METRICS].mean().add_prefix("mean_")
    counts = groups[METRICS].count().add_prefix("count_")
    summary = summary.join(counts)
    summary["availableAnchorCount"] = groups.size()
    summary["completePredictionAnchorCount"] = groups["isComplete"].sum()
    summary = summary.reset_index()
    summary.to_csv(output_root / "baseline_summary.csv", index=False)

    figure, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    plot_metrics = ["pointMeanErrorCm", "pairedImprovementVsRotationCm", "coverage"]
    labels = ["Mean anchor point error (cm)", "Error reduction vs rotation-only (cm)",
              "Valid prediction coverage"]
    for output, group in summary.groupby("output"):
        for axis, metric, label in zip(axes, plot_metrics, labels):
            axis.plot(group["baselineMeters"], group["mean_" + metric], marker="o", label=output)
            axis.set(xlabel="Total camera translation (m)", ylabel=label)
            axis.grid(alpha=0.25)
    axes[0].legend()
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[2].set_ylim(0, 1.05)
    if not complete:
        figure.suptitle(f"Partial experiment: {len(available)}/{len(expected)} cases")
    figure.savefig(output_root / "baseline_curves.png", dpi=150)
    plt.close(figure)
    completion = {
        "expectedCaseCount": len(expected),
        "availableCaseCount": len(available),
        "missingCases": missing,
        "failedMetricRows": failed,
        "complete": complete,
        "aggregation": "Equal weight per anchor; paired changes use its rotation-only score. "
                       "Standard deviations were computed separately.",
    }
    write_json(output_root / "completion.json", completion)
    return completion


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    print(write_report(args.part_roots, args.output_root, args.allow_partial))
