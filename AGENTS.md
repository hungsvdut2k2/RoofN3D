# Roof3D Project — Agent & Learning Instructions

## Project Context
- **Goal:** Stage 1 Computer Vision research project reproducing segmentation SOTA on the **Roof3D** dataset (Zenodo `8300629`, Schuegraf et al. 2023, `dlrPHS/GPUB`) while building CV foundations and research skills from the ground up.
- **Design Spec:** `docs/superpowers/specs/2026-12-08-roof3d-segmentation-research-design.md`
- **Active Plan:** `docs/superpowers/plans/2026-12-08-roof3d-stage1-plan.md`

---

## Teaching & Mentoring Preferences (Follow Strictly)
The researcher is a **beginner in Computer Vision** building genuine foundations and mental models. Future sessions MUST follow these rules:

1. **Start from ground-floor primitives — never jump ahead:**
   - Before introducing any high-level CV paradigm, architecture, or post-processing algorithm (e.g., Watershed, Hungarian matching, multi-task heads), first establish the concrete data representation: what a pixel is, what numbers live in each channel, exact tensor shapes (`(H, W, C)` vs `(C, H, W)`), and what the model's input/output tensors actually look like.
   - Define every domain term (e.g., LoD-1, LoD-2, DSM, RLE, IoU) immediately in plain language the first time it appears.

2. **One small, atomic concept at a time (no information dumps):**
   - Do not bundle multiple big concepts or advanced terminology into one walkthrough.
   - Explain one foundational building block deeply, check that it feels clear and comfortable, and only then layer the next concept on top.

3. **Make concepts visual and concrete:**
   - Prefer concrete numeric examples (e.g., tiny pixel grids with real values), interactive visual widgets (`generative_ui`), or short visualization scripts over abstract prose.

4. **Mentoring mode for coding tasks:**
   - When implementing project code, teach the concept first, provide shapes/signatures/hints, and review the researcher's code rather than writing complete implementations for them (unless they explicitly ask to skip learning for a specific part).

---

## Current Learning Checkpoint (Task 0, Step 1)
- **Recently introduced (check comfort / review as needed before advancing):**
  - RGB images as 3 stacked 2D number grids (R, G, B channels, `0–255`), `(H, W, C)` vs PyTorch `(C, H, W)`, and a single pixel as a 1D tensor of length `C`.
  - Segmentation output as a full-image `(H, W)` pixel label grid (not a list of polygon points): Semantic Segmentation (`1` grid of class IDs) vs. Instance Segmentation (`N` binary `(H, W)` grids, one per object).
  - CityGML Levels of Detail: LoD-0 (2D footprint), LoD-1 (flat extruded box), LoD-2 (accurate simplified roof planes).
- **Next in Task 0, Step 1 (take slowly, one concept at a time):**
  1. How Roof3D turns pixel masks into individual roof instances (Boundary / Separation-Line formulation).
  2. Remote sensing modalities: what a Digital Surface Model (DSM) is and how RGB + DSM work together as a 4-channel `(4, H, W)` tensor.
  3. Evaluation metrics: pixel `IoU` / `F1` vs. COCO `mAP` / `AP50` / `AP75`.
  4. How to read a CV paper systematically (preparing for Schuegraf et al. 2023 & `dlrPHS/GPUB`).
