# Label-Free Martian Crater Detection

Code and configuration for **Label-Free Crater Detection using Grounded SAM and Domain-Guided Self-Training**.

## Abstract

This project investigates crater detection in Martian THEMIS imagery without using crater annotations during pseudo-label generation. Grounded DINO and Segment Anything produce candidate crater masks, which are refined geometrically and filtered with Flexible Black and White Rims (FBWR) criteria. A thesis-specific Cascade Mask R-CNN implementation based on CutLER then performs initial training, three domain-guided self-training rounds, and final standard-loss training.

The repository is intended to support reproducible research experiments. Datasets, model checkpoints, and generated outputs are external artifacts and are not distributed here.

## Paper

This work was presented at **IGARSS 2026** and is published in the
[IEEE Xplore Digital Library](https://ieeexplore.ieee.org/document/11730535).
The paper is also available in the repository as
[IGARSS26_Paper.pdf](docs/IGARSS26_Paper.pdf).

For the current experiment state, verified external artifacts, annotation
policy, and next pipeline steps, see
[docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md).

## Method Overview

```text
THEMIS imagery
    -> Grounded DINO + Segment Anything pseudo-labels
    -> geometric refinement
    -> FBWR filtering
    -> initial Cascade Mask R-CNN training
    -> three self-training rounds
    -> final standard-loss detector
```

The label-generation pipeline does not require crater annotations. The detector training stages use the generated COCO annotations and the model checkpoints produced by preceding stages. Reference crater annotations are reserved for offline evaluation and are not used for training, threshold selection, or pseudo-label generation.

## Experimental Setting

The experiments use the global THEMIS daytime infrared mosaic. Non-overlapping
$512 \times 512$ source tiles are sampled. The corrected images can have
overlapping geographic footprints because the cylindrical-projection correction
widens tiles away from the equator. The corrected dataset therefore uses an
overlap-aware spatial split rather than a random image split. The evaluation
catalog is the Robbins and Hynek Mars crater catalog; it is not required for
the label-free training workflow.

The reported Grounded DINO/SAM settings are the `circle` text prompt, box threshold `0.30`, and text threshold `0.25`. Geometric refinement retains ellipse axis ratios in `[0.7, 1.3]`. Initial FBWR filtering uses threshold `2000` on 8-bit imagery; the normalized detector-side FBWR threshold is `0.03`.

The two FBWR thresholds are intentional: pseudo-label filtering operates on
8-bit grayscale images, while the detector training loss operates on grayscale
tensors normalized to `[0, 1]`. See [docs/fbwr.md](docs/fbwr.md) for the score
units, optimization, and remaining validation work.

## Repository Structure

```text
crater_detection/       Core label-generation and annotation utilities
scripts/                 End-to-end and stage-specific workflow commands
tools/dataset/           THEMIS sources and prepared-dataset documentation
third_party/CutLER/      Vendored thesis-specific CutLER/Detectron2 source
docs/IGARSS26_Paper.pdf PDF of the associated IGARSS 2026 paper
docs/citation.bib       BibTeX citation for the associated paper
```

## Environment Setup

Use separate isolated environments for foundation-model label generation and
CutLER detector training. Their dependency requirements are incompatible:
SAM 3 requires `iopath>=0.1.10`, while Detectron2 0.6 requires
`iopath<0.1.10`.

### Foundation-model environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the PyTorch build selected for the target machine.
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip install "iopath>=0.1.10"
```

Use `.venv` for SAM 3, Grounding DINO, Grounded SAM, FBWR, dataset
preparation, and evaluation. Do not install the CutLER requirements or
Detectron2 into this environment.

### CutLER detector environment

Create a second environment for detector training. Install the same
CUDA-enabled PyTorch build as the foundation-model environment, using the
official PyTorch selector if it is not already available:

```bash
python3.12 -m venv .venv-cutler
.venv-cutler/bin/pip install --upgrade pip
# Install the matching CUDA-enabled PyTorch build here.
.venv-cutler/bin/pip install -r third_party/CutLER/requirements.txt
.venv-cutler/bin/pip install --no-build-isolation -e third_party/CutLER/detectron2
```

The CutLER environment intentionally uses `iopath<0.1.10`. Verify both
environments independently:

```bash
.venv/bin/pip check
.venv-cutler/bin/pip check
PYTHONPATH="$PWD/third_party/CutLER:$PWD/third_party/CutLER/cutler:$PWD/third_party/CutLER/detectron2" \
  .venv-cutler/bin/python -c \
  'import torch, detectron2; import detectron2.data; import detectron2._C; \
   print(torch.cuda.is_available(), torch.cuda.device_count())'
```

Use `--python-executable .venv-cutler/bin/python` when invoking
`scripts/run_training_pipeline.py`. Keep both environment directories local
and untracked.

The Detectron2 source build requires the Python development headers and a C++
compiler. On Debian-based systems, install `python3.12-dev` (matching the
active CutLER interpreter) and `ninja-build` before the editable install.

CPU execution is suitable for schema checks, refinement, FBWR evaluation, and workflow dry runs. Foundation-model inference and detector training can require substantial memory and runtime.

## Data Download

For the published experiment, use the prepared [512x512 supervisor archive](https://drive.google.com/file/d/1DcEOBtmu6AMFUOjjpm2qBpcfyQGBBawa/view?usp=sharing), which contains `_original.png` images, `_marked.png` visualizations, and `labels.json`. After downloading it, run [tools/dataset/prepare_dataset.py](tools/dataset/prepare_dataset.py) to create the repository's split layout. The exact command and latitude filtering are documented in [tools/dataset/README.md](tools/dataset/README.md).

Raw THEMIS imagery is also available from the [THEMIS Image Explorer](http://viewer.mars.asu.edu/faq) and NASA's [Planetary Data System](http://pds-imaging.jpl.nasa.gov/). The optional download helper stores raw source data outside the repository:

```bash
bash tools/dataset/download-themis-data.sh /data/mars
```

See [tools/dataset/README.md](tools/dataset/README.md) for the expected prepared layout. You must also provide:

- a text file listing training images relative to the dataset root (see [tools/dataset/README.md](tools/dataset/README.md));
- the original `labels.json` crater catalog if you want to generate `val_truegt.json` and `test_truegt_clipped.json` for evaluation.

### Corrected 2012 Baseline

The current `regularhd-large/labels.json` labels have been matched to the 2012 Robbins and Hynek catalogue using [tools/dataset/compare_catalog_versions.py](tools/dataset/compare_catalog_versions.py). These are the reference labels currently in use. The 2014 and 2020 catalogue files are retained externally for future comparison and are not currently used by the correction or training workflow.

The trusted `regularhd-large` image/label pair can be corrected with the documented coverage-audit, remosaicking, label-filtering, and manifest workflow in [tools/dataset/README.md](tools/dataset/README.md). The source archive and generated corrected dataset remain external; the repository contains the reproducible code and tests, not the image archive or generated labels.

### Model Checkpoints

Create a directory outside the repository for model files:

```bash
mkdir -p /models
```

Download the Segment Anything ViT-H checkpoint from the [official Segment Anything release](https://github.com/facebookresearch/segment-anything#model-checkpoints):

```bash
curl -L \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth \
  -o /models/sam_vit_h_4b8939.pth
```

Pass this file to label generation with `--sam-checkpoint`:

```text
/models/sam_vit_h_4b8939.pth
```

Grounded DINO is loaded automatically by Transformers from the Hugging Face model repository [`IDEA-Research/grounding-dino-base`](https://huggingface.co/IDEA-Research/grounding-dino-base). No checkpoint path or manual download is required. On first use, Transformers downloads and caches the processor and weights in the Hugging Face cache, normally `~/.cache/huggingface/hub`. Set `HF_HOME` to place that cache elsewhere.

Download the initial CutLER detector checkpoint from the [official CutLER repository](https://github.com/facebookresearch/CutLER):

```bash
curl -L \
  http://dl.fbaipublicfiles.com/cutler/checkpoints/dino_RN50_pretrain_d2_format.pkl \
  -o /models/dino_RN50_pretrain_d2_format.pkl
```

Pass its local path to detector training with `--initial-weights`:

```text
/models/dino_RN50_pretrain_d2_format.pkl
```

The self-training and final stages use checkpoints produced by the preceding stages under `--output-root`; they do not require additional downloaded model files. Do not commit imagery, annotations, checkpoints, or generated runs.

### SAM 3 batch inference

The repository also includes an experimental SAM 3 batch runner in
`crater_detection/sam3_label_generation.py`. Install the official SAM 3 package
in the active environment according to its release instructions, then run a
small subset before launching the full corrected dataset. The runner can
consume the canonical image manifest:

```bash
python -m crater_detection.sam3_label_generation \
  --manifest /home/dcortereal/datasets/ground-truth/corrected-centerlat/corrected-centerlat-manifest.json \
  --image-root /home/dcortereal/datasets/corrected-centerlat \
  --output-json /home/dcortereal/datasets/sam3-runs/corrected-centerlat.json \
  --prediction-dir /home/dcortereal/datasets/sam3-runs/corrected-centerlat-predictions \
  --prompt crater \
  --batch-size 4 \
  --device cuda
```

Each image is checkpointed atomically as a JSON file containing its COCO RLE
masks, bounding boxes, and scores. The final output is a COCO JSON file with
all images and annotations. If the process is interrupted, rerun the same
command with `--resume`; completed per-image checkpoints are skipped and only
missing or invalid predictions are recomputed. The output and checkpoint
directories should remain outside the repository.

To collect several confidence thresholds without rerunning SAM 3, use sweep
mode. SAM 3 is run once with postprocessing configured to retain all
detections, then separate COCO files are written under the threshold output
directory:

```bash
python -m crater_detection.sam3_label_generation \
  --manifest /home/dcortereal/datasets/ground-truth/corrected-centerlat/corrected-centerlat-manifest.json \
  --image-root /home/dcortereal/datasets/corrected-centerlat \
  --threshold-output-dir /home/dcortereal/datasets/sam3-runs/corrected-centerlat-score-sweep \
  --prediction-dir /home/dcortereal/datasets/sam3-runs/corrected-centerlat-score-sweep/all-scores_predictions \
  --score-thresholds 0.2,0.3,0.4,0.5,0.6 \
  --prompt crater \
  --batch-size 4 \
  --device cuda \
  --resume
```

This creates `sam3-all-scores.json` plus
`score-0p20/sam3-crater.json` through `score-0p60/sam3-crater.json`.
The thresholded files contain identical image mappings and differ only in
which annotations meet the requested score threshold.

### Grounding DINO-only batch inference

For box-only Grounding DINO predictions without SAM mask generation, use
`crater_detection/grounding_dino_label_generation.py`:

```bash
python -m crater_detection.grounding_dino_label_generation \
  --manifest /home/dcortereal/datasets/ground-truth/corrected-centerlat/corrected-centerlat-manifest.json \
  --image-root /home/dcortereal/datasets/corrected-centerlat \
  --output-json /home/dcortereal/datasets/dino-runs/full-corrected-centerlat/dino-circle.json \
  --prediction-dir /home/dcortereal/datasets/dino-runs/full-corrected-centerlat/predictions \
  --prompt circle. \
  --box-threshold 0.30 \
  --text-threshold 0.25 \
  --batch-size 1 \
  --device cuda \
  --resume
```

The runner validates the corrected image root against the manifest, writes
bbox-only COCO predictions, and checkpoints each image atomically so interrupted
runs can resume.

### Grounded SAM batch inference

For the combined Grounding DINO and Segment Anything model, use
`crater_detection/grounded_sam_label_generation.py`:

```bash
python -m crater_detection.grounded_sam_label_generation \
  --manifest /home/dcortereal/datasets/ground-truth/corrected-centerlat/corrected-centerlat-manifest.json \
  --image-root /home/dcortereal/datasets/corrected-centerlat \
  --output-json /home/dcortereal/datasets/grounded-sam-runs/corrected-centerlat.json \
  --prediction-dir /home/dcortereal/datasets/grounded-sam-runs/corrected-centerlat-predictions \
  --sam-checkpoint /models/sam_vit_h_4b8939.pth \
  --device cuda \
  --resume
```

All three foundation-model runners use explicit manifest image IDs and include
the manifest fingerprint in checkpoints and final COCO output. Changed,
missing, extra, or dimension-mismatched images are rejected before inference.

### Prediction image mapping invariant

All prediction files that will be compared against one ground-truth file must
use the same `(image_id, file_name)` mapping. The canonical corrected-centerlat
manifest owns that mapping; runners must consume it rather than independently
assigning IDs from directory ordering. The manifest fingerprint is stored in
each checkpoint and final prediction file.

The shared corrected-centerlat evaluation ground truth is kept independently of
any detector run under
`/home/dcortereal/datasets/ground-truth/corrected-centerlat/`:

- `corrected-centerlat-raw.json` preserves the complete reference ellipses and
  their original out-of-frame bounding boxes.
- `corrected-centerlat-clipped.json` clips only the COCO bounding boxes to the
  image boundaries for detector evaluation. The ellipse polygon segmentations
  remain unchanged.

Both files use the same 12,264-image mapping as the SAM 3 and Grounding DINO
runs. Use the clipped file when evaluating image-bounded detector boxes, and
retain the raw file for provenance and geometry audits.

## Step-by-Step Usage

### 1. Generate or process pseudo-labels

The label-generation orchestrator supports the mask-producing backends
Grounded SAM and SAM 3. It runs the selected backend and then applies the same
geometric refinement and FBWR filtering stages. Existing Grounding DINO box
predictions can be processed with `--model grounding-dino --fbwr-only`; this
skips geometric refinement and applies only FBWR.

```bash
python scripts/run_label_generation.py \
  --model sam3 \
  --manifest /home/dcortereal/datasets/ground-truth/corrected-centerlat/corrected-centerlat-manifest.json \
  --image-root /home/dcortereal/datasets/corrected-centerlat \
  --output-dir /home/dcortereal/datasets/sam3-runs/processed-threshold-04 \
  --existing-predictions /home/dcortereal/datasets/sam3-runs/full-corrected-centerlat/sam3-circle-threshold-04.json \
  --prompt circle \
  --device cuda \
  --allow-legacy
```

With `--existing-predictions`, no foundation model is loaded. The file is
validated, copied to `raw/predictions.json`, and processed into
`refined.json`, `fbwr_scored.json`, and `fbwr_filtered.json`. For new inference, omit
`--existing-predictions` and provide the model-specific checkpoint/options.
The FBWR parameters can be overridden with `--fbwr-threshold`,
`--center-window-fraction`, `--rim-margin`, and `--num-angles`.

To score predictions once and defer threshold selection, add
`--fbwr-score-only`. This writes `fbwr_scored.json` without selecting a final
pseudo-label threshold. Later runs can pass
`--existing-fbwr-scores /path/to/fbwr_scored.json` together with a different
`--fbwr-threshold`; cached scores are checked against the refined annotations
and FBWR geometry.

### 2. Prepare the detector dataset

After selecting the pseudo-label file, create the deterministic CutLER dataset
layout:

```bash
python tools/dataset/prepare_training_dataset.py \
  --manifest /home/dcortereal/datasets/ground-truth/corrected-centerlat/corrected-centerlat-manifest.json \
  --image-root /home/dcortereal/datasets/corrected-centerlat \
  --pseudo-labels /home/dcortereal/datasets/sam3-runs/processed-threshold-04/fbwr_filtered.json \
  --ground-truth /home/dcortereal/datasets/ground-truth/corrected-centerlat/corrected-centerlat-clipped.json \
  --output-root /home/dcortereal/datasets/sam3-training-threshold-04 \
  --seed 0 \
  --link-mode symlink
```

The dataset preparation command uses an overlap-aware spatial split by default.
Corrected tiles whose geographic footprints overlap are kept in the same split,
so no training image overlaps a validation or test image. Use
`--split-strategy random` only for legacy comparisons. To inspect the overlap
groups before preparing the dataset, run
`tools/dataset/audit_spatial_overlap.py` with the canonical manifest.

For a latitude-balanced evaluation while preserving overlap groups, use
`--split-strategy spatial_latitude_stratified` with `--train-ratio 0.7` and
`--val-ratio 0.15`. This distributes groups across 20-degree latitude bands;
the remaining 15% is assigned to test. The original contiguous spatial split
is retained as a separate latitude-shift evaluation.

This creates `train/`, `val/`, `test/`, `annotations/`, and
`split-manifest.json`. The pseudo-labels are used only for
`annotations/train_initial.json`; validation and test annotations come from
the centralized reference ground truth.

### 3. Run detector training and self-training

The training runner launches initial training, inference and annotation
merging for three rounds, and final standard-loss training:

```bash
python scripts/run_training_pipeline.py \
  --dataset-root /home/dcortereal/datasets/sam3-training-threshold-04 \
  --initial-annotations /home/dcortereal/datasets/sam3-training-threshold-04/annotations/train_initial.json \
  --initial-weights /models/dino_RN50_pretrain_d2_format.pkl \
  --annotations-dir /home/dcortereal/datasets/sam3-training-threshold-04/annotations \
  --output-root /home/dcortereal/datasets/sam3-training-threshold-04/training \
  --standard-loss-config third_party/CutLER/cutler/model_zoo/configs/CutLER-CraterDataset/cascade_mask_rcnn_R_50_FPN_final.yaml \
  --python-executable .venv-cutler/bin/python
```

To run only the initial detector training before evaluating its checkpoint,
add `--initial-only`:

```bash
python scripts/run_training_pipeline.py \
  --dataset-root /home/dcortereal/datasets/sam3-training-threshold-1500-spatial \
  --initial-annotations /home/dcortereal/datasets/sam3-training-threshold-1500-spatial/annotations/train_initial.json \
  --initial-weights /home/dcortereal/models/dino_RN50_pretrain_d2_format.pkl \
  --annotations-dir /home/dcortereal/datasets/sam3-training-threshold-1500-spatial/annotations \
  --output-root /home/dcortereal/datasets/sam3-training-threshold-1500-spatial/training \
  --standard-loss-config third_party/CutLER/cutler/model_zoo/configs/CutLER-CraterDataset/cascade_mask_rcnn_R_50_FPN_final.yaml \
  --python-executable .venv-cutler/bin/python \
  --initial-only
```

This creates `training/initial-training/` and stops before inference,
self-training, or final standard-loss training. Evaluate
`model_final.pth` on the fixed spatial validation and test datasets before
starting the complete pipeline.

#### Experiment 1: longer initial training

The first improvement experiment tests whether the baseline detector was
undertrained. It keeps the same SAM 3 pseudo-labels, architecture, pretrained
weights, spatial split, and evaluation protocol, but increases
`SOLVER.MAX_ITER` from `4000` to `20000`. Use a new output directory so the
baseline checkpoint remains unchanged:

```bash
.venv-cutler/bin/python scripts/run_training_pipeline.py \
  --dataset-root /home/dcortereal/datasets/sam3-training-threshold-1500-spatial \
  --initial-annotations /home/dcortereal/datasets/sam3-training-threshold-1500-spatial/annotations/train_initial.json \
  --initial-weights /home/dcortereal/models/dino_RN50_pretrain_d2_format.pkl \
  --annotations-dir /home/dcortereal/datasets/sam3-training-threshold-1500-spatial/annotations \
  --output-root /home/dcortereal/datasets/sam3-training-threshold-1500-spatial/training/initial-training-20k \
  --base-config third_party/CutLER/cutler/model_zoo/configs/CutLER-CraterDataset/cascade_mask_rcnn_R_50_FPN_modified_long.yaml \
  --standard-loss-config third_party/CutLER/cutler/model_zoo/configs/CutLER-CraterDataset/cascade_mask_rcnn_R_50_FPN_final.yaml \
  --python-executable .venv-cutler/bin/python \
  --num-gpus 1 \
  --initial-only
```

Compare the resulting checkpoint on the fixed validation set before starting
self-training. Do not use validation or test reference annotations as
training labels.

#### Reproducible multi-seed robustness runs

Use the robustness orchestrator when evaluating training variability. It
samples unique run seeds from a recorded master seed, assigns runs to GPUs in
round-robin order, copies the fixed initial pseudo-labels into isolated run
directories, and writes `experiment.json` before launching detached screens:

```bash
.venv-cutler/bin/python scripts/run_robustness_experiment.py \
  --runs 5 \
  --master-seed 20261203 \
  --experiment-root /home/dcortereal/datasets/robustness/large-hybrid-conf075-official \
  --dataset-root /home/dcortereal/datasets/large-only-hybrid-confidence075-training-balanced-70-15-15 \
  --initial-weights /home/dcortereal/models/dino_RN50_pretrain_d2_format.pkl \
  --standard-loss-config third_party/CutLER/cutler/model_zoo/configs/CutLER-CraterDataset/cascade_mask_rcnn_R_50_FPN_final.yaml \
  --python-executable .venv-cutler/bin/python \
  --gpus 0,1
```

For exact reproduction, provide an explicit list instead:

```bash
--seeds 0,1,2,3,4
```

The manifest records every seed, GPU, command, screen, and log path. Each run
has its own annotations and training output directory. The orchestrator does
not perform locked-test evaluation; evaluate completed checkpoints on
validation first and aggregate the results before authorizing any test run.

#### Controlled augmentation experiment: disable copy-paste

High-confidence triage indicates that the detector has both inherited
pseudo-label errors and detector-only false positives. To test whether the
aggressive copy-paste augmentation contributes to the detector-only errors,
run the same 20,000-iteration schedule with only `DATALOADER.COPY_PASTE`
disabled:

```bash
.venv-cutler/bin/python scripts/run_training_pipeline.py \
  --dataset-root /home/dcortereal/datasets/sam3-training-threshold-1500-spatial \
  --initial-annotations /home/dcortereal/datasets/sam3-training-threshold-1500-spatial/annotations/train_initial.json \
  --initial-weights /home/dcortereal/models/dino_RN50_pretrain_d2_format.pkl \
  --annotations-dir /home/dcortereal/datasets/sam3-training-threshold-1500-spatial/annotations \
  --output-root /home/dcortereal/datasets/sam3-training-threshold-1500-spatial/training/initial-training-20k-no-copy-paste \
  --base-config third_party/CutLER/cutler/model_zoo/configs/CutLER-CraterDataset/cascade_mask_rcnn_R_50_FPN_modified_no_copy_paste.yaml \
  --standard-loss-config third_party/CutLER/cutler/model_zoo/configs/CutLER-CraterDataset/cascade_mask_rcnn_R_50_FPN_final.yaml \
  --python-executable .venv-cutler/bin/python \
  --num-gpus 1 \
  --initial-only
```

Compare the 15,000-iteration checkpoint from this run with the existing 15k
checkpoint. This keeps the architecture, labels, pretrained weights, split,
optimizer schedule, and evaluation protocol fixed while changing only
copy-paste augmentation.

### 4. Run the complete workflow

The combined command performs inference or existing-prediction processing,
dataset preparation, initial training, three self-training rounds, and final
standard-loss training:

```bash
python scripts/run_full_pipeline.py \
  --model sam3 \
  --manifest /home/dcortereal/datasets/ground-truth/corrected-centerlat/corrected-centerlat-manifest.json \
  --image-root /home/dcortereal/datasets/corrected-centerlat \
  --ground-truth /home/dcortereal/datasets/ground-truth/corrected-centerlat/corrected-centerlat-clipped.json \
  --existing-predictions /home/dcortereal/datasets/sam3-runs/full-corrected-centerlat/sam3-circle-threshold-04.json \
  --initial-weights /models/dino_RN50_pretrain_d2_format.pkl \
  --output-root /home/dcortereal/datasets/sam3-training-threshold-04 \
  --label-python-executable .venv/bin/python \
  --training-python-executable .venv-cutler/bin/python \
  --allow-legacy
```

Use `--python-executable` only when all stages intentionally share one
environment. The explicit label and training options avoid mixing the SAM 3
and CutLER dependency sets.

Add `--dry-run` to inspect the generated commands without loading models or
starting training.

### 4. Evaluate the final detector

Create the evaluation ground truth once, then evaluate the final checkpoint. The full evaluation command and dataset registration details are documented in [tools/dataset/README.md](tools/dataset/README.md). In brief:

```bash
python crater_detection/export_coco.py \
  --ellipse-labels /data/mars/labels.json \
  --image-root /data/mars/test \
  --output-json /data/mars/annotations/test_truegt_clipped.json \
  --clip-bboxes

CRATER_DATASET_ROOT=/data/mars \
CRATER_ANNOTATIONS_DIR=/data/mars/annotations \
PYTHONPATH="$PWD/third_party/CutLER" \
python third_party/CutLER/cutler/train_net.py \
  --num-gpus 1 \
  --config-file third_party/CutLER/cutler/model_zoo/configs/CutLER-CraterDataset/cascade_mask_rcnn_R_50_FPN_final.yaml \
  --test-dataset crater_dataset_test \
  --eval-only \
  TEST.DETECTIONS_PER_IMAGE 100 \
  MODEL.WEIGHTS /data/mars-runs/training/final-standard-loss/model_final.pth \
  OUTPUT_DIR /data/mars-runs/evaluation
```

This writes the scored detector predictions to `/data/mars-runs/evaluation/inference/coco_instances_results.json`.

### 5. Evaluate bbox predictions

Use the standard COCO bbox evaluator for primary detector results. It validates
the canonical image mapping and reports both the standard COCO AP/AR
size ranges and a second set using the project's crater-size thresholds:

```text
small:  bbox area < pi*5^2
medium: pi*5^2 <= bbox area < pi*20^2
large:  bbox area >= pi*20^2
```

The custom ranges use bbox area for both ground truth and detections, so their
size assignment is independent of model-specific `area` fields:

```bash
python -m tools.evaluation.evaluate_coco_bbox \
  --manifest /home/dcortereal/datasets/ground-truth/corrected-centerlat/corrected-centerlat-manifest.json \
  --ground-truth /home/dcortereal/datasets/ground-truth/corrected-centerlat/corrected-centerlat-clipped.json \
  --model sam3=/home/dcortereal/datasets/sam3-runs/full-corrected-centerlat/sam3-circle-threshold-04.json \
  --model gdino=/home/dcortereal/datasets/dino-runs/full-corrected-centerlat/dino-circle.json \
  --output-dir /home/dcortereal/datasets/evaluation/corrected-centerlat \
  --allow-legacy
```

Use `--allow-legacy` only for outputs created before manifest metadata was
added. New manifest-aware outputs should be evaluated without it. The report is written to `coco_bbox_metrics.json`. Each model contains
`standard_coco` and `custom_bbox_area` metric groups.

The evaluator also writes three figures:

- `coco_precision_recall.png` — precision-recall curves by project size;
- `coco_ap_vs_iou.png` — AP as the IoU threshold increases;
- `coco_ap_by_size.png` — grouped AP comparison using standard COCO and
  project-specific size ranges.

### 6. Plot supplementary bbox diagnostics by crater size

After evaluation, use the same clipped COCO ground truth and one or more
prediction files to create supplementary greedy precision, recall, and F1 curves for all objects and each project size:

```bash
python -m tools.evaluation.plot_bbox_diagnostics \
  --manifest /home/dcortereal/datasets/ground-truth/corrected-centerlat/corrected-centerlat-manifest.json \
  --ground-truth /data/mars/annotations/test_truegt_clipped.json \
  --model Label-Free=/data/mars-runs/evaluation/inference/coco_instances_results.json \
  --model Supervised=/data/mars-runs/supervised/evaluation/inference/coco_instances_results.json \
  --output-dir /data/mars-runs/plots \
  --allow-legacy
```

Repeat `--model LABEL=JSON` for every scored model you want to compare. The
JSON can be a Detectron2 `coco_instances_results.json` list or a COCO object
containing an `annotations` list. The script uses score-ranked greedy bbox
matching at IoU thresholds `0.1` through `0.9`, retains predictions of every
size, and evaluates the project size categories by ground-truth bbox area. It
writes `greedy_bbox_metrics_all.png`,
`greedy_bbox_metrics_by_size.png`, and `greedy_bbox_metrics.json`. Use
`--allow-legacy` only for files created before manifest metadata was added.

## Reported Result

In the accompanying paper, the label-free approach improves the zero-shot baseline from 10.1 AP50 to 56.2 AP50, approximately 86% of the reported fully supervised reference performance. These values are included for context and should be interpreted together with the paper's evaluation protocol.

## Configuration

The crater-specific configurations are under `third_party/CutLER/cutler/model_zoo/configs/CutLER-CraterDataset/`:

- `cascade_mask_rcnn_R_50_FPN_modified.yaml`: initial training;
- `cascade_mask_rcnn_R_50_FPN_modified_no_droploss.yaml`: initial-training
  Drop Loss ablation;
- `cascade_mask_rcnn_R_50_FPN_self_train_modified.yaml`: self-training rounds with FBWR-enhanced DropLoss;
- `cascade_mask_rcnn_R_50_FPN_self_train_modified_no_droploss.yaml`:
  self-training Drop Loss ablation;
- `cascade_mask_rcnn_R_50_FPN_final.yaml`: final standard-loss training.

Dataset registration is configured through the environment variables set by `scripts/run_training_pipeline.py`. The runner accepts explicit path overrides for experiments.

## Citation

If you use this software, please cite the associated IGARSS 2026 paper. The
paper was presented at IGARSS 2026 and is published in
[IEEE Xplore](https://ieeexplore.ieee.org/document/11730535); its PDF is
available in [docs/IGARSS26_Paper.pdf](docs/IGARSS26_Paper.pdf). GitHub
citation metadata is available in [CITATION.cff](CITATION.cff), and a BibTeX
entry is available in [docs/citation.bib](docs/citation.bib).

## License and Acknowledgments

Original repository code is released under the [MIT License](LICENSE). The `third_party/CutLER/` directory contains source derived from CutLER and Detectron2 and retains its applicable upstream licenses. Grounded DINO, Segment Anything, THEMIS imagery, crater metadata, and model checkpoints remain subject to their respective licenses and terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
