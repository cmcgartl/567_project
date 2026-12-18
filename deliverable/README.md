# VGGT parallax experiment

This code-only copy contains dataset rendering code, the fixed rendering plan and dataset manifest, VGGT inference/evaluation code, and one Colab notebook. Data set and results can be found at: 

rendered RGB inputs: https://drive.google.com/file/d/13dfLCyY6S4PLDNrMaQaCDBiXlYu3GItB/view?usp=drive_link

ground truth data: https://drive.google.com/file/d/1D_1Wd391mC91-Ckd3ejN2v3h3_tRuyI8/view?usp=drive_link

Results: https://drive.google.com/drive/folders/1TvaqXGLGrye8SFroQRjLWYXK6y94AuDF?usp=drive_link, 
## Run the experiment

Use `Colab/vggt_experiment.ipynb` on branch `experiment_deliverable`, after committing and pushing the code. Set `PART_ID` to your fixed assignment (1–4), and edit the dataset and results paths. The assignments contain 38/37/37/37 anchors, respectively.

1. Point the notebook at the existing dataset directory on Google Drive. It must contain `Inputs/` and `dataset_manifest.json`. The large `Assets/` tree is only needed to render the dataset again. For the local commands below, replace `../Dataset` with the path to the complete downloaded dataset.
2. Select Python 3.12 (Colab runtime version 2026.07) and a T4 GPU. Set `STAGE = "inference"` and run from the top.
3. After inference finishes, select a CPU runtime, set `STAGE = "evaluation"`, and rerun from the top using the same results directory and part.
4. The last cell writes the part's metric tables and baseline curves to `part_<N>_of_4/report/`. Collect all four part folders for the final merge.

Each completed case is saved to Drive before the next begins. A `.partial` file is renamed after writing finishes. Rerunning skips completed predictions and scores. `PILOT_ONLY = True` runs the first assigned anchor at all ten baselines; set it to `False` to finish the assignment.

Inference uses the original `facebook/VGGT-1B` checkpoint and bundled model implementation. The notebook retains Colab's CUDA-compatible Torch/torchvision and installs the pinned requirements. CPU evaluation never loads the model or checkpoint. Use a fresh results directory for changed inference settings. Scores from an earlier trimmed evaluator that lack median/P90 fields are automatically recomputed during CPU evaluation, using the saved raw predictions.

From `Experiment/`, the equivalent local commands are:

```bash
python -m pip install --no-deps ../ThirdParty/vggt
python -m pip install -r requirements_full_experiment.txt

# Optional staging to faster local storage.
python dataset.py --source ../Dataset --destination /path/local_dataset --part 1

python run_experiment.py --dataset-root ../Dataset --output-root /path/results \
  --part 1 --stage inference --checkpoint /path/vggt_1b.pt
python run_experiment.py --dataset-root ../Dataset --output-root /path/results \
  --part 1 --stage evaluation

python report.py \
  --part-roots /path/results/part_1_of_4 /path/results/part_2_of_4 \
               /path/results/part_3_of_4 /path/results/part_4_of_4 \
  --output-root /path/final_report
```

Add `--pilot` to the run command for a pilot, or `--allow-partial` to the report command for an explicitly incomplete report. A finished individual part is still a partial view of the 1,490-case experiment.

## Dataset layout

Each `Dataset/Inputs/<anchor>/` contains:

```text
reference/
    ground_truth.npz       # Anchor-visible XYZ points and their pixel coordinates.
    camera.npz             # GT calibration and coordinate transforms.
    depth/00.npz           # GT optical depth for frame 00.
sets/
    set_00/rgb/00.png       # One shared anchor RGB for all ten conditions.
    set_00/rgb/01.png ... 09.png
    set_00/anchor_visibility.npz
    set_01/rgb/01.png ... 09.png
    set_01/anchor_visibility.npz
    ...
    set_09/rgb/01.png ... 09.png
    set_09/anchor_visibility.npz
```

There are 13,559 physical RGB files. The nine repeated frame-00 copies per anchor are omitted; `dataset.image_paths()` inserts the shared `set_00/rgb/00.png` into every sequence. This preserves the original ten input images and their order. Use this helper in external scripts rather than assuming each case has its own `00.png`.

`dataset_manifest.json` indexes the cases. `Experiment/Inputs/FullExperiment/assignments.json` fixes the four disjoint assignments. Per-case/anchor audit manifests and standalone validity-mask files are unnecessary: GT pixel coordinates already define the evaluated surface.

## Regenerate the dataset

Rendering requires the scene assets from the full dataset on Drive. Restore them as `Dataset/Assets/`, or pass `--workspace /path/to/Assets` to the renderer. Rendering uses a separate Habitat environment:

```bash
conda env create -f Dataset/Code/environment.yml
conda activate replica-parallax-render
python Dataset/Code/render.py --output /path/new_dataset

# Optional small reproduction run.
python Dataset/Code/render.py --output /path/new_subset --anchors A010 A059 A079
```

Choose a new output directory. The renderer reads the fixed camera poses, yaw/pitch sweeps, translation directions, sensor settings, and scene mappings in `Dataset/render_plan.json`. It uses the 58 prepared Replica/ReplicaCAD scene/layout configurations from the separately supplied `Dataset/Assets/`, including the GLTF/GLB meshes, textures, URDFs, scene configurations, and navigation meshes. Asset-relative paths are preserved; folders named `ReplicaFullTextureSmoke` and `ReplicaPreview` contain scenes used by the experiment. These are ready-to-render assets; downloading/converting source meshes and manually choosing the anchors are outside this workflow.

The renderer writes the same deduplicated input layout shown above. Anchor selection and initial poses remain fixed by the plan. The baseline distances are 0, 1, 2.5, 5, 10, 20, 35, 50, 75, and 100 cm; each condition uses the original ten-frame yaw sweep and 518 × 392 image grid.

## Code and numerical protocol

`dataset.py` loads/stages the dataset; `alignment.py` wraps Open3D alignment; `metrics.py` scores frame 00; `run_experiment.py` runs inference or CPU evaluation; `report.py` merges metric rows and plots the baseline curves. Rendering uses `geometry.py`, `habitat_scene.py`, and `render.py` under `Dataset/Code/`.

Both the depth + camera and direct point heads are evaluated at the stored GT pixels. Each head gets its own similarity fit: seed-0 sampling of up to 100,000 paired points, Open3D RANSAC with scaling and a 2%-of-GT-diagonal threshold, then five refits retaining the best 80% of residuals. RANSAC uses three-point samples, 100,000 iterations, and 0.999 confidence. Its original paired-fit fallback is retained. All points remain in the final errors, including those excluded while fitting. There is no confidence filtering or test-time bundle adjustment.

Shared-surface errors use the fixed stride-8 intersection of visibility across all views and all ten conditions, reusing the full-target transform. Depth metrics use its scale without a separate depth fit. Pixel grids, finite predictions, full coverage, and finite positive-scale alignment are checked before accepting scores.

## Paper results

The saved metric rows retain every scalar needed by the current draft:

- Full-anchor and shared-surface mean point error in centimeters, for both heads.
- Full-anchor median and 90th-percentile point error, computed within each anchor.
- Depth AbsRel and the fraction satisfying delta < 1.25.
- Coverage and point counts, alignment transforms/scales, and anchor/condition identifiers.

`report.py` exports per-anchor JSON/CSV, equal-anchor means and contributor counts, paired full-anchor reductions versus rotation-only, and `baseline_curves.png`. Summaries of per-anchor medians/P90s are averages of those per-anchor values. Raw predictions retain `depth`, `world_points`, `world_to_camera`, and `intrinsics`, allowing pixel-level errors to be recomputed.

As arranged with the team, the separate Table 2 standard-deviation calculations, bootstrap confidence intervals, improved-anchor counts, Figures 2–3, and appendix visualization scripts remain in teammates' deliverables. Their inputs are preserved here: per-anchor scores, all baseline conditions, RGBs, GT/calibration/visibility, and saved raw predictions. The appendix heatmaps use nearest-neighbor distances from aligned predictions to GT, which differ from the paper's corresponding-pixel quantitative errors. The paper's bootstrap seed/resample count and SD convention must come from the teammates' reporting implementation.

Model weights and historical prediction/results archives are not bundled; rerunning inference creates the raw results in the chosen output directory. The report's comparisons quoted from other papers are literature results, rather than extra model runs in this experiment.

## Third-party source

`ThirdParty/vggt/` contains the model/runtime modules from upstream revision `a288dd0f14786c93483e45524328726ab7b1b4ce`, its packaging file, and license. Retained modules are unmodified; unused COLMAP/export and auxiliary visualization/tracking utilities are omitted. The model's own tracking-head modules remain because the default model/checkpoint constructs them. Keep the bundled VGGT license with its source and the ReplicaCAD license with the separately distributed assets.

## Code-only copy

The original `final_experiment_deliverable/` is unchanged. This copy omits generated RGBs, depth maps, ground-truth point clouds, visibility arrays, and the large source scene assets. `Dataset/Code/`, `render_plan.json`, and `dataset_manifest.json` are retained. The renderer needs the separately stored scene assets; inference and evaluation need the separately stored rendered inputs.

The Colab notebook currently checks out `final_experiment_deliverable/` from the original repository. If publishing this copy in a new repository, update its repository URL, branch, and package paths to match the new layout.
