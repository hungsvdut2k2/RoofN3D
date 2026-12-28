# Roof3D Stage 1 Segmentation Research & Learning Plan

> **Execution Mode:** **Mentored Hands-On Execution** — For every task, we **learn the CV & research concepts first**, then the researcher writes the code guided by signatures, tests, and code review (per `mentoring` skill). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an installable Python package (`roof3d`) locally on Mac, install and train on Google Colab Pro (5 TB Drive), reproduce the official Roof3D RGB+DSM segmentation baseline in Week 1, reproduce a modern SOTA segmentation model in Weeks 2–3, and complete a quantitative + qualitative error analysis in Week 4 — while learning Computer Vision and research skills from the ground up.

**Architecture:** A clean `src/roof3d/` Python package (`pyproject.toml`) separating data loading/tiling (`data/`), RGB+DSM baseline and modern SOTA models (`models/`), mixed-precision Drive-checkpointed training (`training/`), and COCO + pixel segmentation evaluation (`eval/`). Thin Colab notebooks in `notebooks/` install the package via `pip install -e .` (or `pip install git+...`) and invoke package entrypoints, keeping all logic version-controlled and locally unit-tested with `pytest`.

**Tech Stack:** Python 3.10+, PyTorch 2.x, `timm`, `torchvision`, `pycocotools`, `rasterio` (or `tifffile`), `albumentations`, `pytest`, Google Colab Pro (T4/L4/V100), Google Drive (5 TB).

**Spec:** `docs/superpowers/specs/2026-12-08-roof3d-segmentation-research-design.md`

## Global Constraints
- Dataset: Zenodo `8300629` (Roof3D: Section+Plane, Europe) exclusively for Stage 1.
- Packaging: Training and evaluation code MUST live in an installable local Python package (`pyproject.toml` + `src/roof3d/`) installed on the fly in Colab Pro.
- Compute: Must train reliably on Colab Pro T4/L4/V100 (15–24 GB VRAM) using `torch.amp` mixed precision, gradient accumulation, and Google Drive checkpoint resuming; A100 must NOT be assumed.
- Timeline: 4 weeks total; **Week 1 intermediate supervisor check-in** requires a working, evaluated official baseline.
- Mentoring Rule: Learn CV concepts first before coding each task; researcher writes the implementation, AI mentors and reviews.

## Review Focus
1. **DSM NoData / NaN / extreme elevation values:** Raw `.tif` DSMs often contain NoData sentinels (e.g., `-9999` or `NaN`); `normalize_dsm` must mask/impute them cleanly so training never produces `NaN` losses.
2. **RGB–DSM spatial & channel misalignment:** RGB (`3×H×W`, `uint8`) and DSM (`1×H×W`, `float32`) may differ in dtype or have off-by-one border dimensions; the dataset loader must assert matching `(H, W)` and return a deterministic `4×H×W` float tensor (or `3×H×W` when `use_dsm=False`).
3. **Empty tiles / zero-instance patches:** Patches with no buildings or roof planes must not crash loss computation or COCO `mAP` evaluation.
4. **Colab session disconnect mid-epoch/between epochs:** Checkpointing must save model, optimizer, scaler, epoch, and best metric atomically to Google Drive and resume cleanly without resetting learning rate or overwriting the best checkpoint.
5. **Overfitting/pipeline bugs hidden by long GPU runs:** Every model and training loop must pass a local 1-batch overfit smoke test on Mac CPU/MPS before spending Colab Pro GPU units.

---

## Week 1 — CV Foundations + Official Baseline (Milestone 1: Supervisor Check-in)

### Task 0: CV Foundations Crash Course & Paper Dissection (Concept-First, No Code Yet)
**Learn First:**
- 2D image segmentation taxonomy: **semantic segmentation** vs. **instance segmentation** vs. **boundary/separation-line formulation** (how Roof3D turns pixel masks into individual building sections & roof planes).
- Remote sensing modalities: what a **Digital Surface Model (DSM)** is, how it differs from RGB, and why elevation edges reveal roof ridges/planes.
- How **evaluation metrics** work: `IoU`, `F1/Dice`, and **COCO `mAP` / `AP50` / `AP75`** (precision-recall across IoU thresholds).
- Research skill: how to read a CV paper systematically (Abstract → Figures → Method → Experiments/Tables → Limitations).

**Files:**
- Create: `docs/literature/roof3d-paper-notes.md`

- [ ] **Step 1:** Walk through the 4 CV foundation concepts interactively with examples and mini-checks until clear.
- [ ] **Step 2:** Read Schuegraf et al. (2023) (*ROOF3D*) and inspect `github.com/dlrPHS/GPUB` structure; record dataset splits, preprocessing, baseline architecture, loss, and reported benchmark numbers in `docs/literature/roof3d-paper-notes.md`.
- [ ] **Step 3:** Verify Zenodo `8300629` download onto Google Drive (5 TB) and inspect one sample tile's file structure.
- [ ] **Step 4:** Commit notes: `git add docs/literature/roof3d-paper-notes.md && git commit -m "docs: add Roof3D paper notes and CV foundations"`

---

### Task 1: Installable Python Package Scaffold (`roof3d`)
**Learn First:**
- Why researchers package code with `pyproject.toml` (`src/` layout) instead of writing monolithic Colab notebooks, and how `pip install -e .` works locally and on Colab.

**Files:**
- Create: `pyproject.toml`
- Create: `src/roof3d/__init__.py`
- Create: `src/roof3d/config.py`
- Create: `tests/test_package.py`

**Interfaces:**
- Produces: `roof3d.__version__: str`, `roof3d.config.TrainConfig` dataclass (`data_dir`, `patch_size: int = 512`, `overlap: int = 256`, `use_dsm: bool = True`, `batch_size: int = 4`, `grad_accum_steps: int = 4`, `lr: float = 1e-4`, `epochs: int = 50`, `seed: int = 42`, `checkpoint_dir: str`).

- [ ] **Step 1: Write failing test** in `tests/test_package.py` asserting `import roof3d` succeeds, `roof3d.__version__` is a non-empty string, and `TrainConfig(data_dir="x", checkpoint_dir="y")` instantiates with spec defaults (`patch_size == 512`, `overlap == 256`, `use_dsm is True`).
- [ ] **Step 2: Run test to verify failure:** `pytest tests/test_package.py -v` → Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Create `pyproject.toml`, `src/roof3d/__init__.py`, and `src/roof3d/config.py`** and install editable locally (`pip install -e ".[dev]"`).
- [ ] **Step 4: Run test to verify pass:** `pytest tests/test_package.py -v` → Expected: PASS.
- [ ] **Step 5: Commit:** `git add pyproject.toml src/roof3d tests/test_package.py && git commit -m "chore: scaffold installable roof3d package"`

---

### Task 2: Dataset Preprocessing, Tiling & PyTorch `Dataset` (`src/roof3d/data/`)
**Learn First:**
- How PyTorch `Dataset` & `DataLoader` work (`__len__`, `__getitem__`, tensor shapes `(C, H, W)`).
- Percentile clipping for RGB (2nd–98th percentile → `[-1, 1]`), relative height normalization + NoData handling for DSM, and decoding COCO RLE masks with `pycocotools`.
- Why overlapping `512×512` patches (`256` px overlap) prevent border artifacts in aerial imagery.

**Files:**
- Create: `src/roof3d/data/preprocessing.py`
- Create: `src/roof3d/data/dataset.py`
- Create: `tests/test_data.py`

**Interfaces:**
- Produces:
  - `normalize_rgb(rgb: np.ndarray) -> np.ndarray` (clips 2nd–98th percentile, scales to `float32` in `[-1.0, 1.0]`).
  - `normalize_dsm(dsm: np.ndarray, nodata: float | None = None) -> np.ndarray` (replaces `NaN`/NoData with tile median, centers/scales to `float32`, never returns `NaN`/`Inf`).
  - `Roof3DDataset(root_dir: str, split: str, patch_size: int = 512, overlap: int = 256, use_dsm: bool = True, transforms=None)` returning `dict`: `{"image": FloatTensor[C, H, W], "semantic_mask": LongTensor[H, W], "boundary_mask": LongTensor[H, W], "instances": dict, "meta": dict}` where `C == 4` if `use_dsm` else `3`.

- [ ] **Step 1: Write failing tests** in `tests/test_data.py`:
  - `test_normalize_rgb_range`: output dtype `float32`, values in `[-1.0, 1.0]`.
  - `test_normalize_dsm_handles_nan_and_nodata`: input with `np.nan` and `-9999.0` produces finite `float32` output (Review Focus #1).
  - `test_dataset_returns_aligned_rgb_dsm_and_empty_tile`: synthetic fixture with 1 annotated tile and 1 empty tile checks `(4, 512, 512)` vs `(3, 512, 512)` toggle, asserts spatial alignment check raises `ValueError` on mismatched RGB/DSM sizes, and verifies empty tile returns valid zero masks without crashing (Review Focus #2, #3).
- [ ] **Step 2: Run test to verify failure:** `pytest tests/test_data.py -v` → Expected: FAIL.
- [ ] **Step 3: Implement `preprocessing.py` and `dataset.py`** (mapped to actual Zenodo `8300629` file layout verified in Task 0).
- [ ] **Step 4: Run test to verify pass:** `pytest tests/test_data.py -v` → Expected: PASS.
- [ ] **Step 5: Commit:** `git add src/roof3d/data tests/test_data.py && git commit -m "feat(data): add Roof3D preprocessing and PyTorch Dataset"`

---

### Task 3: Official Baseline RGB+DSM Segmentation Model (`src/roof3d/models/baseline.py`)
**Learn First:**
- Encoder–Decoder (U-Net / UResNet34) architecture: skip connections, receptive fields, and why high-res skip features matter for sharp roof boundaries.
- Multi-modal fusion: early fusion (4-channel input) vs. two-stream feature fusion (*Fuse-UResNet*, fusing RGB and DSM encoder features at each scale).
- Multi-task heads: predicting semantic classes + separation boundaries simultaneously.

**Files:**
- Create: `src/roof3d/models/baseline.py`
- Create: `tests/test_baseline_model.py`

**Interfaces:**
- Consumes: `image: FloatTensor[B, C, H, W]` (`C=4` or `C=3`).
- Produces: `FuseUResNet(num_semantic_classes: int, num_boundary_classes: int, use_dsm: bool = True, encoder_name: str = "resnet34", pretrained: bool = True) -> nn.Module` whose `forward(x)` returns `{"semantic_logits": FloatTensor[B, num_semantic_classes, H, W], "boundary_logits": FloatTensor[B, num_boundary_classes, H, W]}`.

- [ ] **Step 1: Write failing tests** in `tests/test_baseline_model.py`:
  - `test_fuse_uresnet_forward_rgb_dsm`: input `(2, 4, 512, 512)` produces expected logit shapes and finite gradients on `.backward()`.
  - `test_fuse_uresnet_forward_rgb_only`: `use_dsm=False` with `(2, 3, 512, 512)` works cleanly (future-proofs Stage 4 Vietnam ablation).
- [ ] **Step 2: Run test to verify failure:** `pytest tests/test_baseline_model.py -v` → Expected: FAIL.
- [ ] **Step 3: Implement `FuseUResNet`** in `src/roof3d/models/baseline.py` using `timm` encoder backbones + decoder with RGB/DSM feature fusion blocks.
- [ ] **Step 4: Run test to verify pass:** `pytest tests/test_baseline_model.py -v` → Expected: PASS.
- [ ] **Step 5: Commit:** `git add src/roof3d/models/baseline.py tests/test_baseline_model.py && git commit -m "feat(models): add FuseUResNet RGB+DSM baseline model"`

---

### Task 4: Evaluation Metrics & Post-Processing (`src/roof3d/eval/`)
**Learn First:**
- Converting pixel semantic + boundary predictions into individual roof-plane / building-section instances (connected components / watershed).
- Computing pixel `IoU` / `F1` vs. COCO instance `mAP`, `AP50`, `AP75` using `pycocotools`.

**Files:**
- Create: `src/roof3d/eval/metrics.py`
- Create: `src/roof3d/eval/postprocess.py`
- Create: `tests/test_eval.py`

**Interfaces:**
- Produces:
  - `masks_to_instances(semantic_pred: np.ndarray, boundary_pred: np.ndarray) -> list[dict]` (returns instance binary masks + scores).
  - `compute_pixel_metrics(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> dict[str, float]` (`miou`, `f1`).
  - `compute_coco_map(pred_instances: list[dict], gt_instances: list[dict]) -> dict[str, float]` (`mAP`, `AP50`, `AP75`).

- [ ] **Step 1: Write failing tests** in `tests/test_eval.py`:
  - `test_perfect_predictions_give_one`: identical masks yield `miou == 1.0`, `f1 == 1.0`, `AP50 == 1.0`.
  - `test_empty_ground_truth_and_predictions`: empty tile inputs return finite dict without raising `ZeroDivisionError` (Review Focus #3).
- [ ] **Step 2: Run test to verify failure:** `pytest tests/test_eval.py -v` → Expected: FAIL.
- [ ] **Step 3: Implement `postprocess.py` and `metrics.py`**.
- [ ] **Step 4: Run test to verify pass:** `pytest tests/test_eval.py -v` → Expected: PASS.
- [ ] **Step 5: Commit:** `git add src/roof3d/eval tests/test_eval.py && git commit -m "feat(eval): add instance post-processing and pixel/COCO metrics"`

---

### Task 5: Training Loop, Drive Checkpointing & First Colab Baseline Run (Week 1 Milestone)
**Learn First:**
- Segmentation loss functions (Cross-Entropy + Dice loss for imbalanced boundaries).
- Mixed precision (`torch.amp`), gradient accumulation (simulating larger batches on T4/L4 VRAM), and the **overfit-on-1-batch sanity check** (the #1 CV debugging habit).

**Files:**
- Create: `src/roof3d/training/losses.py`
- Create: `src/roof3d/training/trainer.py`
- Create: `notebooks/01_colab_train_baseline.ipynb`
- Create: `tests/test_training.py`
- Create: `docs/experiments/exp01-baseline.md`

**Interfaces:**
- Consumes: `TrainConfig`, `Roof3DDataset`, `FuseUResNet`, `compute_pixel_metrics`, `compute_coco_map`.
- Produces: `Trainer(model, config, train_loader, val_loader)` with `fit() -> dict`, `save_checkpoint(path)`, `load_checkpoint(path)`.

- [ ] **Step 1: Write failing tests** in `tests/test_training.py`:
  - `test_overfit_one_batch_decreases_loss`: 15 steps on 1 synthetic batch drops loss by >50% (Review Focus #5).
  - `test_checkpoint_save_and_resume_preserves_state`: saving at epoch 1 and resuming restores exact epoch counter, model weights, optimizer state, and `best_metric` (Review Focus #4).
- [ ] **Step 2: Run test to verify failure:** `pytest tests/test_training.py -v` → Expected: FAIL.
- [ ] **Step 3: Implement `losses.py` and `trainer.py`**.
- [ ] **Step 4: Run test to verify pass:** `pytest tests/test_training.py -v` → Expected: PASS.
- [ ] **Step 5: Create thin Colab notebook** `notebooks/01_colab_train_baseline.ipynb` (mounts Drive, `pip install`s `roof3d` package, launches `Trainer.fit()`).
- [ ] **Step 6: Run baseline on Colab Pro**, record validation/test metrics + sample prediction visuals in `docs/experiments/exp01-baseline.md` for **Week 1 Supervisor Check-in**.
- [ ] **Step 7: Commit:** `git add src/roof3d/training notebooks/01_colab_train_baseline.ipynb tests/test_training.py docs/experiments/exp01-baseline.md && git commit -m "feat(training): add mixed-precision Trainer and Week 1 baseline run"`

---

## Weeks 2–3 — Full Baseline Parity & Modern SOTA Reproduction

### Task 6: Literature Mini-Survey & Modern SOTA Selection
**Learn First:**
- How to read a SOTA landscape critically: comparing architectures, input modalities (RGB vs. RGB+DSM), parameter counts, VRAM cost, and whether reported metrics are truly comparable.

**Files:**
- Create: `docs/literature/roof3d-sota-survey.md`

- [ ] **Step 1:** Survey papers citing Schuegraf et al. (2023) / Roof3D (2023–2026) and tabulate architectures, modalities, code availability, and reported scores.
- [ ] **Step 2:** Pick one Colab-feasible modern SOTA segmentation model (if no citing paper has public Colab-feasible 2D RGB+DSM code, select the fallback: **Mask2Former** or **SegFormer** with an RGB+DSM fusion adapter).
- [ ] **Step 3:** Commit: `git add docs/literature/roof3d-sota-survey.md && git commit -m "docs: add Roof3D SOTA literature survey and model selection"`

---

### Task 7: Modern SOTA Model Wrapper & Reproduction (`src/roof3d/models/sota.py`)
**Learn First:**
- How Vision Transformer segmentation decoders work (hierarchical multi-scale attention in SegFormer / Swin, or mask-classification queries in Mask2Former) vs. CNN U-Net decoders.

**Files:**
- Create: `src/roof3d/models/sota.py`
- Create: `tests/test_sota_model.py`
- Create: `notebooks/02_colab_train_sota.ipynb`
- Create: `docs/experiments/exp02-sota.md`

**Interfaces:**
- Consumes: Same `Roof3DDataset`, `Trainer`, and `eval/` harness as Task 3–5 (guarantees apples-to-apples comparison on the exact same split).
- Produces: `SotaRoofSegmenter(...) -> nn.Module` matching the same forward/eval contract (or COCO instance output contract).

- [ ] **Step 1: Write failing tests** in `tests/test_sota_model.py` verifying forward shapes, finite backward pass, and 1-batch overfit smoke test on CPU/MPS (Review Focus #5).
- [ ] **Step 2: Run test to verify failure:** `pytest tests/test_sota_model.py -v` → Expected: FAIL.
- [ ] **Step 3: Implement `src/roof3d/models/sota.py`** wrapping pretrained backbone/head (`transformers`/`timm`/official module) with RGB+DSM fusion adapter.
- [ ] **Step 4: Run tests to verify pass:** `pytest tests/test_sota_model.py -v` → Expected: PASS.
- [ ] **Step 5: Train & evaluate on Colab Pro** via `notebooks/02_colab_train_sota.ipynb` on the exact same full split as the baseline; log results in `docs/experiments/exp02-sota.md`.
- [ ] **Step 6: Commit:** `git add src/roof3d/models/sota.py tests/test_sota_model.py notebooks/02_colab_train_sota.ipynb docs/experiments/exp02-sota.md && git commit -m "feat(models): add modern SOTA segmenter and Colab reproduction"`

---

## Week 4 — Quantitative Comparison & Failure-Mode Error Analysis (Bridge to Stage 2)

### Task 8: Error Analysis Toolkit & Stage 1 Research Summary (`src/roof3d/eval/visualize.py`)
**Learn First:**
- How to do real CV error analysis (not just looking at one scalar mAP): stratifying errors by building size, roof complexity, shadow/occlusion, and DSM noise to generate testable hypotheses for Stage 2.

**Files:**
- Create: `src/roof3d/eval/visualize.py`
- Create: `tests/test_visualize.py`
- Create: `docs/experiments/stage1-summary-and-error-analysis.md`

**Interfaces:**
- Consumes: Saved predictions + ground truth from `exp01-baseline` and `exp02-sota`.
- Produces: `plot_prediction_grid(rgb, dsm, gt_mask, pred_mask, save_path)` and `rank_worst_tiles(per_tile_metrics, k=10) -> list[dict]`.

- [ ] **Step 1: Write failing test** in `tests/test_visualize.py` verifying `rank_worst_tiles` returns the `k` lowest-scoring tiles in ascending order and `plot_prediction_grid` writes a valid PNG file.
- [ ] **Step 2: Run test to verify failure:** `pytest tests/test_visualize.py -v` → Expected: FAIL.
- [ ] **Step 3: Implement `src/roof3d/eval/visualize.py`** and run `pytest tests/test_visualize.py -v` → Expected: PASS.
- [ ] **Step 4: Generate top-10 worst failure visualizations** for both baseline and SOTA, categorize failure modes, and write `docs/experiments/stage1-summary-and-error-analysis.md` (with 2–3 concrete hypotheses for Stage 2 + notes on what may break on Vietnamese UAV imagery in Stage 4).
- [ ] **Step 5: Commit:** `git add src/roof3d/eval/visualize.py tests/test_visualize.py docs/experiments/stage1-summary-and-error-analysis.md && git commit -m "docs(eval): add Stage 1 comparison table and error analysis"`
