# Repository Evaluation, Improvement Roadmap & Domain Transfer Guide

This document summarizes a technical audit of the **FFHQ-detect-face-wrinkles** repository, cataloging concrete bugs, methodological limitations, a prioritized roadmap of improvements, and guidelines for transferring this pipeline to other thin/curvilinear segmentation domains such as **blood vessel segmentation**.

---

## 1. Repository & Engineering Assessment

### Strengths
- **End-to-end workflow**: Covers data preparation, training, evaluation, Hugging Face Hub `safetensors` weight distribution (`scripts/download_weights.py`), and a Spaces-ready Gradio demo (`app.py`).
- **Self-contained inference**: Vendoring BiSeNet in `bisenet/` eliminates external `sys.path` dependencies, and `requirements-demo.txt` cleanly separates lightweight demo dependencies from full training dependencies.
- **Testing & licensing clarity**: CPU-only `pytest` unit tests (`tests/`) using `pretrained=False` avoid network calls in CI, and the repository clearly distinguishes the MIT code license from the CC BY-NC-SA 4.0 license on weights and data.

### Concrete Bugs & Engineering Issues

| Priority | Location | Issue | Impact |
| :--- | :--- | :--- | :--- |
| **Critical** | `train.py` (lines 98–104) | `val_dataset` is passed `transform=transform` (i.e., `get_augmentation_transforms()` whenever `augmentation: True`). | Validation metrics, early stopping, and `ReduceLROnPlateau` are evaluated on randomly rotated, blurred, and noisy images every epoch. |
| **High** | `config.yaml` (line 12) vs. `train.py` (lines 38, 76, 95) | `config.yaml` sets `dilate_mask: True`, while `train.py` reads `config.get("dilate_masks", False)` (plural typo) and hardcodes `dilate_mask=False`. | Mask dilation setting in `config.yaml` is silently ignored. |
| **High** | `config.yaml` (line 19) vs. `app.py` (lines 64–70) | `config.yaml` defaults to `use_attention: True`, whereas `app.py` instantiates `UNet(...)` with default `use_attention=False`. | Models trained with the default config will fail to load into the Gradio demo without manual code edits. |
| **Medium** | `evaluate.py` (lines 66–132) | `losses["combined_loss"]` is initialized to `0.0` and never accumulated in the loop. | `results["combined_loss"]` is always reported as `0.0`. |
| **Medium** | `evaluate.py` (lines 183–187, 155–158) | `true_mask` and `pred_mask` retain shape `(1, H, W)` when passed to `create_overlay`, which assigns into a 2D slice `(H, W)`. | Shape mismatch / broadcasting error when logging or saving validation overlays. |
| **Medium** | `train.py` (lines 84–88) | `random_split` is called twice with the same `generator`, discarding the first split. | Unnecessary work and confusing split reproducibility. |
| **Medium** | `utils/dataset_loading.py` (lines 87–122, 212) | Images/masks are resized to `512x512` up to three times (PIL resize, internal `basic_transform`, and `A.Resize(512, 512)` inside `get_augmentation_transforms()`). | Redundant compute and risk of unintended interpolation on thin binary masks. |
| **Low** | `app.py` (lines 105–109) & `face_detection.py` (lines 11–31) | Haar-cascade `detect_face` only emits a warning without cropping to the face; `calculate_wrinkle_metrics` divides wrinkle pixels by total `512x512` frame area instead of face-skin area. | Uncropped images get squashed; reported wrinkle percentage depends on how much of the frame the face fills. |

---

## 2. Methods & Approach Critique

### Face-Parsing Pre-Masking
- **Strength**: Masking out non-face/non-nose regions with BiSeNet removes hair strands, eyelashes, clothing, and background clutter that otherwise produce heavy false positives on thin dark lines.
- **Limitation**: Hard zero-masking creates sharp artificial step edges along the face contour, which can trigger false positive responses along the mask boundary.

### Model Architecture (`unet/unet_model.py`, `unet/unet_parts.py`)
- **Early spatial resolution loss**: Downsampling 1024×1024 FFHQ images to 512×512 and passing them through ResNet50's stem (`conv1` stride 2 → 256×256, `maxpool` stride 2 → 128×128) reduces spatial resolution by **4× before `encoder1`**. Moreover, `up5` has `x2_channels=0` (no full-resolution 512×512 skip connection). Fine 1–3 px wrinkles lose high-frequency detail early in the network.
- **Non-standard `AttentionGate` wiring**: In `UNet.forward` (`unet/unet_model.py`, lines 94–98), the gating signal `g` comes from encoder stages (`x4, x3, x2, x1`) rather than upsampled decoder stages (`up1`, `up2`, etc.).
- **Element-wise vs. spatial dropout**: `DoubleConv` (`unet/unet_parts.py`, line 22) applies `nn.Dropout(p=0.2)` rather than `nn.Dropout2d(p=0.2)`, which is less effective for regularizing 2D convolutional feature maps.

### Unused Weak Supervision
- The FFHQ-Wrinkle dataset provides **50,000 weak texture-map wrinkle masks** alongside the 1,000 manual masks. Currently, only the ~1,000 manual masks (~800 training images) are used. Pretraining on the 50k weak masks before fine-tuning on manual labels is a major untapped performance gain.

### Loss Functions (`losses.py`)
- **Numerical stability**: `binary_focal_loss` manually applies `torch.sigmoid` → `torch.clamp` → `torch.log` instead of using `F.binary_cross_entropy_with_logits`, which is less numerically stable under AMP (`fp16`).
- **Empty-mask behavior in `dice_loss`**: `dice_loss` computes per-image Dice and averages across the batch. For young faces with 0 wrinkle pixels, `union = pred.sum()`, leading to noisy gradients on tiny false positives.
- **Topology blindness**: Pixel-wise Focal + Dice losses do not explicitly penalize breaks/fragmentation along curvilinear wrinkle lines.

---

## 3. Evaluation Methodology Gaps

1. **No held-out test set**: `test_percent: 0` in `config.yaml`, and early stopping, checkpoint selection, and LR scheduling all rely on the same validation split.
2. **No published quantitative benchmark**: `README.md` does not report Dice, IoU, or PR-AUC for the released `wrinkle_model.safetensors` checkpoint.
3. **AUROC is misleading at 0.03% foreground**: With 99.97% true negatives, ROC-AUC can easily exceed 0.95 despite poor precision. **PR-AUC (Average Precision)** is much more informative under extreme class imbalance.
4. **Fixed 0.5 threshold**: With `alpha=0.9` focal loss and extreme imbalance, output probabilities are not calibrated around `0.5`; validation threshold sweeping (maximizing F1/IoU) is missing.
5. **Full-frame instead of ROI-restricted metrics**: Evaluating over the entire 512×512 frame (including black masked-out background) inflates AUROC and obscures true skin-region performance.
6. **Lack of boundary/topology metrics**: For 1–2 px wide structures, a 1-pixel shift yields `0` IoU even when visually accurate. **Boundary F1 / Normalized Surface Distance (1–2 px tolerance)** and **clDice (centerline Dice)** are better aligned with perceived accuracy.

---

## 4. Prioritized Improvement Roadmap

### Phase 1 — Correctness & Hygiene (Immediate)
- [x] **Fix validation transforms** in `train.py`: pass `get_debug_transforms()` (no random augmentations) to `val_dataset`.
- [x] **Wire `dilate_mask` consistently**: read `config.get("dilate_mask", False)` in `train.py` and pass it only to `train_dataset` (never `val_dataset`).
- [x] **Remove duplicate `random_split`** in `train.py`.
- [x] **Fix `evaluate.py` bugs**: accumulate `losses["combined_loss"]` and squeeze the channel dimension before calling `create_overlay`.
- [x] **Consolidate resizing** in `utils/dataset_loading.py` so images/masks are resized once with explicit `INTER_LANCZOS4` (image) and `INTER_NEAREST` (mask).
- [x] **Sync model config between training and inference**: save a `model_config.json` alongside checkpoints and auto-detect `use_attention` in `app.py`.
- [x] **Support a proper train/val/test split** in `train.py` (`create_dataset_splits` with `test_percent` support; baseline metrics still to be published in `README.md` after retraining).

### Phase 2 — Modeling & Training Quality
- [ ] **Preserve high-resolution detail**:
  - Train at **1024×1024** or on **512×512 random crops** at native 1024 resolution with overlapping sliding-window inference.
  - Add a **stride-1 full-resolution skip connection** before ResNet downsampling, or benchmark architectures designed for fine structures (e.g., UNet++, HRNet, ConvNeXt-UNet).
- [ ] **Pretrain on weak labels**: Pretrain on the 50,000 `weak_wrinkle_masks`, then fine-tune on `manual_wrinkle_masks`.
- [x] **Upgrade losses**:
  - Rewrote `binary_focal_loss` using `F.binary_cross_entropy_with_logits` for AMP stability.
  - Added **batch-level (micro) Dice** (`batch_dice=True`) to stabilize empty-mask batches.
  - Added **soft-clDice** (`soft_cldice_loss`) to encourage continuous, unbroken wrinkle predictions.
- [x] **ROI-masked loss & metrics**: Added `roi_mask` support to `binary_focal_loss`, `dice_loss`, and `calculate_wrinkle_metrics` (wired in `app.py`).
- [x] **Switch `nn.Dropout` → `nn.Dropout2d`** in `DoubleConv`, and wired `AttentionGate` to decoder features in `UNet.forward`.

### Phase 3 — Evaluation & Product
- [x] **Add imbalance- & topology-aware metrics** to `evaluate.py`: **PR-AUC** (`BinaryAveragePrecision`), **clDice** (`cldice_score`), and **Boundary F1 (2 px tolerance)** (`boundary_f1_score`).
- [x] **Add validation threshold tuning**: Added `find_best_threshold()` and configurable `threshold` parameter in `evaluate.py`.
- [ ] **Improve `app.py` face preprocessing**: replace Haar-cascade detection with a modern detector (e.g., MediaPipe or RetinaFace) to crop/align the face before resizing (ROI-based wrinkle percentage is now implemented).

---

## 5. Transferability to Vessel Segmentation

Wrinkle segmentation and **blood vessel segmentation** (retinal fundus: DRIVE, STARE, CHASE_DB1, FIVES; X-ray coronary angiography: ARCADE; 3D CTA/MRA/OCTA) share the same core challenges: **thin curvilinear/tubular structures**, **severe foreground/background imbalance**, **multi-scale caliber** (major vessels vs. capillaries), and **ROI masking**.

### Side-by-Side Adaptation Guide

| Dimension | Facial Wrinkles (This Repo) | Vessel Segmentation (Recommended Adaptation) |
| :--- | :--- | :--- |
| **ROI Masking** | BiSeNet face + nose mask | Field-of-View (FOV) mask (fundus) or anatomical ROI mask; restrict both **loss** and **metrics** strictly to the ROI. |
| **Resolution & Architecture** | Resized to 512×512; 4× early ResNet stem downsampling | **Never downsample capillaries away.** Use native-resolution **patch-based training + overlapping sliding-window inference**, and include a **stride-1 full-resolution skip connection** (or `nnU-Net` / `FR-UNet` / `ConvNeXt-UNet`). |
| **Loss Function** | Focal + per-image Dice | **BCE/Focal + batch Dice/Tversky + soft-clDice** to preserve vascular tree connectivity and prevent broken vessels (critical for downstream tortuosity, branching, or FFR analysis). |
| **Weak Supervision / Pretraining** | 50k texture-map weak masks | Use **Frangi / Sato / Hessian vesselness filters** to generate cheap weak labels for pretraining (direct analogue to FFHQ-Wrinkle), or initialize from medical foundation models (e.g., RETFound for fundus). |
| **Data Augmentation** | ±15° rotation, horizontal flip, CLAHE | Vessels have no canonical "up" orientation: add **full 360° rotations, vertical + horizontal flips, elastic deformations, gamma/illumination jitter**, and green-channel/CLAHE preprocessing (for retinal fundus). |
| **Dimensionality** | 2D RGB | Directly reusable for **2D** (fundus, X-ray angiography); for **3D** (CTA, MRA, OCTA), transition to 3D convolutions (`nnU-Net` 3D full-res) or 2.5D multi-slice inputs. |
| **Evaluation Metrics** | Precision, Recall, F1, IoU, AUROC | Add **clDice**, **Betti number error** ($\beta_0$ connected components, $\beta_1$ loops), **PR-AUC**, **Sensitivity at fixed Specificity**, and metrics **stratified by vessel caliber** (thick vs. thin vessels). |

### Minimal Checklist to Fork This Repo for 2D Vessel Segmentation
1. Complete **Phase 1** fixes above (clean validation transforms, ROI-masked loss/metrics, proper train/val/test split).
2. Replace `WrinkleDataset` resizing with **random native-resolution patch cropping** (e.g., 256×256 or 512×512) during training and **overlapping sliding-window inference** during validation/testing.
3. Add a **stride-1 full-resolution encoder stage** (skip connection into `up5`) so thin capillaries are not lost in ResNet's `conv1` + `maxpool`.
4. Add **soft-clDice** to `losses.py` and **PR-AUC + clDice** to `evaluate.py`.
5. Expand `get_augmentation_transforms()` to include 90°/360° rotations, vertical flips, and elastic/illumination augmentations.
