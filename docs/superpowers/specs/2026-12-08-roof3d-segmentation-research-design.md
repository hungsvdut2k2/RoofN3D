# Roof3D Segmentation Research Project — Design Document

**Date:** 2026-12-08  
**Project Repo:** `/Users/viethungnguyen/RoofN3D` *(repo folder currently named `RoofN3D`; optional rename to `Roof3D` later)*  
**Target Dataset:** Roof3D — Zenodo Record [`8300629`](https://zenodo.org/records/8300629) (DLR — German Aerospace Center; Schuegraf et al., ISPRS Annals 2023; companion repo [`dlrPHS/GPUB`](https://github.com/dlrPHS/GPUB))

---

## 1. Intent & The Why

This project is a supervisor-assigned Computer Vision research project with a four-stage arc:
1. **Reproduce SOTA segmentation** on the European **Roof3D** dataset (current focus).
2. **Identify limitations** of the reproduced SOTA through systematic quantitative and qualitative error analysis.
3. **Propose and test an improvement** grounded in a concrete hypothesis addressing those limitations.
4. **Evaluate cross-region generalization** by running inference on **Vietnamese UAV imagery** to assess whether models trained on European buildings transfer to Vietnam.

Equally important is the **learning goal**: the researcher is new to Computer Vision (currently familiar with CNN and Vision Transformer basics) and wants to build genuine **research skills** (reading papers critically, running controlled experiments, logging metrics, diagnosing failure modes) and **CV engineering skills** (segmentation pipelines, multi-modal RGB+DSM inputs, PyTorch training/evaluation) by writing the code hands-on under mentoring.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals (Stage 1 — Segmentation SOTA Reproduction)
- **Verify and understand the dataset:** Download/inspect Zenodo `8300629` (RGB aerial imagery, Digital Surface Models / DSMs, and instance segmentation masks in COCO/RLE format for building sections and LoD-2 roof planes), including splits, resolutions, and label distributions.
- **Master core segmentation concepts in practice:** Understand semantic vs. instance segmentation, boundary/separation-line targets, multi-modal RGB+DSM fusion, and evaluation metrics (primary: COCO `mAP` / `AP50` / `AP75`; diagnostic: pixel `IoU` / `F1`).
- **Reproduce a faithful official baseline (Week 1 intermediate milestone):** Train and evaluate the official Roof3D RGB+DSM segmentation baseline (FCN / UResNet-style multi-task architecture from Schuegraf et al. / `dlrPHS/GPUB`) on Colab Pro, recording reproducible metrics for the Week 1 supervisor check-in.
- **Reproduce a modern SOTA segmentation model on Roof3D (Weeks 2–3):** Survey papers citing Roof3D (2023–2026), select the strongest reproducible SOTA segmentation model that fits Colab Pro constraints (or adapt a strong modern segmentation SOTA with RGB+DSM fusion if no citing paper has public Colab-feasible code), reproduce its results on the same full test split, and compare against the official baseline.
- **Produce a clean research repository (Week 4):** Modular PyTorch codebase, reproducible experiment configs/logs, and a Stage 1 summary table + error-analysis notes ready to share with the supervisor and launch Stage 2.

### Non-Goals (Deferred Beyond Stage 1)
- Full 3D LoD-2 mesh reconstruction or CAD/CityGML export (only polygonization/mask metrics needed to compare segmentation SOTA are in scope).
- Collecting, annotating, or fine-tuning on Vietnamese UAV data (belongs to Stage 4).
- Training massive vision backbones that require multi-GPU clusters or guaranteed A100 access.
- Building a production deployment service or web UI.

### Anti-Goals (What Would Count as Failure Even If Numbers Work)
- **Black-box copying:** Running an external repo's training script without understanding how the dataloader, loss function, fusion block, or evaluation metric works.
- **Unreproducible experiments:** Untracked hyperparameters, missing random seeds, or undocumented data preprocessing that cannot be defended to a supervisor.
- **Ghost-written code:** Having the AI assistant write the implementation instead of mentoring the researcher to write, debug, and understand it.

---

## 3. Dataset & Domain Context

- **Dataset:** Roof3D (`https://zenodo.org/records/8300629`) — European (German) aerial remote sensing data developed by DLR.
- **Modalities:**
  - Very High-Resolution (VHR) **RGB aerial imagery**
  - Co-registered **Digital Surface Models (DSM)** (elevation/height rasters)
  - **Ground-truth instance segmentation annotations** (building sections and individual LoD-2 roof planes, using COCO/RLE mask encoding and/or boundary separation masks)
- **Standard Tiling:** Large aerial tiles sliced into overlapping patches (e.g., `512×512` with `256` px overlap in `dlrPHS/GPUB`).
- **Known Open Unknown (for Stage 4):** Whether the future Vietnamese UAV test data will be **RGB-only** or **RGB + photogrammetric DSM** is not yet confirmed. Stage 1 keeps the pipeline modular so RGB-only vs. RGB+DSM input channels can be toggled cleanly for later ablation.

---

## 4. Constraints

- **Timeline & Milestones:** **4 weeks total** for Stage 1, with an **intermediate supervisor check-in in Week 1** requiring a working, evaluated official baseline.
- **Compute & Storage:** Google **Colab Pro** for training (T4 / L4 / V100 reliably available; A100 is difficult to allocate and must not be assumed) paired with **5 TB Google Drive** storage (ample space for the full Zenodo `8300629` dataset, pre-sliced patches, and training checkpoints). Local Mac (`/Users/viethungnguyen/RoofN3D`) is used for code editing, literature notes, dataset exploration on small samples, and lightweight unit/smoke tests.
- **Memory & Runtime Discipline:** Pipelines must support mixed precision (`torch.amp` FP16/BF16), gradient accumulation, checkpoint resuming to Google Drive (to survive Colab session disconnects), and fast sanity checks on a tiny subset (e.g., 1–2 tiles / overfit-on-one-batch test) before full training runs.
- **Mentoring Contract & Code Boundary:** The researcher writes the code. The AI mentor researches papers/docs, co-designs architecture, explains concepts, provides shapes/signatures/toy syntax examples, and reviews code in depth — withholding full paste-ready implementations unless the researcher explicitly opts out for a specific piece.
  - *From-scratch vs. library boundary (Agent Call):* In Phase 1.2 (official baseline), the researcher writes the PyTorch `Dataset`, RGB+DSM fusion module, training loop, and evaluation harness (using pretrained `timm`/`torchvision` encoders). In Phase 1.3 (modern SOTA), we wrap pretrained backbones/heads (`transformers`/`timm`/`torchvision` or official model modules) inside our own `src/training/` and `src/eval/` harness so the researcher retains full understanding without spending months re-implementing complex Transformer heads from scratch.

---

## 5. Approaches Considered

| Approach | Summary | Trade-offs |
|---|---|---|
| **A. Official Baseline First → Modern SOTA** *(Selected)* | Study paper + `dlrPHS/GPUB`, build/reproduce the official RGB+DSM FCN/UResNet baseline on Colab Pro, then survey citing papers and reproduce a stronger modern SOTA segmentation model (e.g., Transformer-based) on the same split. | **Pros:** Best CV & research learning curve; Colab-friendly; yields a real baseline-vs-SOTA comparison table for the supervisor.<br>**Cons:** Two modeling rounds instead of one. |
| **B. Jump Straight to Newest SOTA** | Pick the single highest-scoring recent SOTA paper on Roof3D and reproduce only that model. | **Pros:** Fastest path to one headline number.<br>**Cons:** Steep debugging curve for a CV newcomer; heavier compute demands may break on T4/L4; high risk of black-box execution. |
| **C. Dual-Track RGB-Only vs. RGB+DSM from Day 1** | Reproduce the official baseline in both RGB+DSM and RGB-only modes immediately. | **Pros:** Early insight into DSM dependency for Vietnam UAV transfer.<br>**Cons:** Doubles Colab training budget prematurely before confirming whether Vietnamese UAV data includes DSMs. |

**Decision:** **Approach A** (agent recommendation, accepted by researcher to proceed into planning).

---

## 6. Stage 1 Architecture & Working Structure

### Repository Layout *(Decided: Installable Python Package)*
The training and evaluation codebase is developed locally as an **installable Python package** (`pyproject.toml` + `src/roof3d/`), tested locally on small samples/smoke tests, and installed on the fly in Colab Pro (`pip install -e .` or `pip install git+...`) for GPU training.

```text
RoofN3D/
├── pyproject.toml               # Installable package config (pip install on Colab)
├── docs/
│   ├── superpowers/specs/       # Approved design docs & plans
│   ├── literature/              # Paper notes & SOTA comparison table
│   └── experiments/             # Experiment logs (configs, metrics, error analysis)
├── src/roof3d/
│   ├── data/                    # Dataset loader, RGB+DSM preprocessing, patch tiling, augmentations
│   ├── models/                  # Baseline (RGB+DSM fusion FCN/UResNet) & SOTA model wrappers
│   ├── training/                # Train/val loops, mixed precision, Drive checkpointing
│   └── eval/                    # Segmentation metrics (IoU, F1, COCO mAP) & error visualization
├── notebooks/                   # Thin Colab Pro notebooks (install package + run training/eval)
└── tests/                       # Fast local smoke tests (shapes, mask decoding, overfit-1-batch)
```

### Stage 1 Phases & 4-Week Schedule *(Agent Call)*
1. **Phase 1.0 — Repo Setup & Dataset Exploration (Days 1–2):** Download/inspect Zenodo `8300629` onto Google Drive, verify exact folder layout, channel statistics (RGB & DSM), and visualize sample tiles + COCO/RLE ground-truth masks.
2. **Phase 1.1 — Paper Dissection & CV Foundations (Days 2–3):** Read Schuegraf et al. (2023) and inspect `dlrPHS/GPUB`; map every paper component (tiling, normalization, RGB+DSM fusion, loss, post-processing, metrics) to concrete CV concepts.
3. **Phase 1.2 — Official Baseline Reproduction (Days 3–7 — *Week 1 Supervisor Check-In*):** Researcher implements (with mentoring) the data pipeline, baseline RGB+DSM segmentation model, training loop with Colab Drive checkpointing, and official evaluation metrics; verify via overfit-1-batch before running on Colab Pro to deliver Week 1 baseline numbers.
4. **Phase 1.3 — Full-Dataset Parity, Literature Mini-Survey & Modern SOTA Reproduction (Weeks 2–3):** Finalize full-dataset baseline parity, survey papers citing Roof3D (2023–2026), select one Colab-feasible modern SOTA segmentation model (fallback: adapt a strong modern SOTA such as Mask2Former or SegFormer with an RGB+DSM fusion adapter if no citing paper has public Colab-feasible code), and evaluate it on the exact same train/val/test split.
5. **Phase 1.4 — Baseline vs. SOTA Error Analysis (Week 4 — *Bridge to Stage 2*):** Produce quantitative comparison table + visual gallery of worst failure cases (e.g., dense roofs, shadows, complex ridges, noisy DSMs) to formulate hypotheses for Stage 2.

---

## 7. Decisions vs. What's Left to the Builder

### Decided by Researcher
- Target dataset: Zenodo `8300629` (Roof3D, Europe) — exclusive focus for Stage 1.
- Immediate focus: Stage 1 segmentation SOTA reproduction within the 4-stage research arc (SOTA → limitations → improvement → Vietnamese UAV inference).
- Timeline: 4 weeks total for Stage 1, with an intermediate supervisor check-in for the first baseline in Week 1.
- Learning mode: **Learn CV foundations first** before coding each component, then write code hands-on under mentoring.
- Packaging & workflow: Develop training code as an **installable Python package** locally on Mac, then install and run on the fly in **Google Colab Pro** (assume T4/L4/V100, not A100) backed by **5 TB Google Drive**.

### Agent Calls (Reviewable by Researcher)
- Selected **Approach A** (official baseline first, then modern SOTA).
- **Task & metrics scope:** Follow Zenodo `8300629` (*Section+Plane*) & Schuegraf et al. (2023) — segment both building sections and LoD-2 roof planes, using COCO instance metrics (`mAP`, `AP50`, `AP75`) as primary benchmark plus pixel `IoU` / `F1` as diagnostics.
- **From-scratch vs. library boundary:** Researcher writes `Dataset`, RGB+DSM fusion block, training loop, and eval harness using pretrained encoders in Phase 1.2; wraps pretrained modern SOTA models (`transformers`/`timm`/`torchvision`) inside our own training/eval harness in Phase 1.3.
- **Phase 1.3 SOTA fallback:** If no paper citing Roof3D has public Colab-feasible 2D RGB+DSM segmentation code, adapt a strong general-purpose modern segmentation SOTA (e.g., Mask2Former or SegFormer with RGB+DSM fusion) on the exact same split.
- Modular `src/` + thin `notebooks/` layout so code is version-controlled locally and executed cleanly on Colab Pro.
- Local Mac used for code editing and fast synthetic/single-tile smoke tests; Colab Pro used for real training.
- Mixed precision + Google Drive checkpointing baked into the training loop from day one.
- Leaving the local folder named `RoofN3D` for now (easy to rename later if desired).

### Left to the Builder (Implementation Planner)
- Exact Python/PyTorch/timm/pycocotools dependency versions compatible with Colab Pro.
- Specific modern SOTA paper choice in Phase 1.3 (determined after inspecting citing papers and verifying code/compute fit).
- Exact hyperparameters (batch size, learning rate, scheduler, epoch count) tuned to T4/L4 VRAM limits.
- Specific experiment tracking tool (e.g., lightweight CSV/Markdown logs + Weights & Biases or TensorBoard).
