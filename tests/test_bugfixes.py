"""Regression tests for concrete bugs in train.py and evaluate.py."""

import importlib
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image


def _import_with_stubs(module_name, stub_names):
    """Import a module while temporarily stubbing optional heavy dependencies."""
    added = []
    for name in stub_names:
        if name not in sys.modules:
            parts = name.split(".")
            for i in range(1, len(parts) + 1):
                sub = ".".join(parts[:i])
                if sub not in sys.modules:
                    mod = types.ModuleType(sub)
                    if sub == "torchmetrics.classification":
                        for cls_name in (
                            "BinaryAUROC",
                            "BinaryAveragePrecision",
                            "BinaryF1Score",
                            "BinaryJaccardIndex",
                            "BinaryPrecision",
                            "BinaryRecall",
                        ):
                            setattr(mod, cls_name, type(cls_name, (), {}))
                    sys.modules[sub] = mod
                    added.append(sub)
    try:
        if module_name in sys.modules:
            return importlib.reload(sys.modules[module_name])
        return importlib.import_module(module_name)
    finally:
        for sub in reversed(added):
            sys.modules.pop(sub, None)


def _make_synthetic_dir(tmp_path, count=10):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()
    for i in range(count):
        img = Image.fromarray(
            (np.random.rand(64, 64, 3) * 255).astype(np.uint8), mode="RGB"
        )
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[10:20, 10:20] = 255
        img.save(image_dir / f"{i:05d}.png")
        Image.fromarray(mask, mode="L").save(mask_dir / f"{i:05d}.png")
    return image_dir, mask_dir


def test_create_train_val_datasets_isolates_augmentations_and_dilation(tmp_path):
    train_mod = _import_with_stubs(
        "train",
        [
            "yaml",
            "wandb",
            "matplotlib",
            "matplotlib.pyplot",
            "torchmetrics",
            "torchmetrics.classification",
        ],
    )
    image_dir, mask_dir = _make_synthetic_dir(tmp_path, count=10)

    train_set, val_set = train_mod.create_train_val_datasets(
        image_dir=image_dir,
        mask_dir=mask_dir,
        val_percent=0.2,
        augmentation=True,
        dilate_mask=True,
        seed=42,
    )

    assert len(train_set) == 8
    assert len(val_set) == 2
    assert set(train_set.indices).isdisjoint(set(val_set.indices))
    assert set(train_set.indices) | set(val_set.indices) == set(range(10))

    # Train gets dilation and augmentations; val gets neither
    assert train_set.dataset.dilate_mask is True
    assert val_set.dataset.dilate_mask is False

    # Validation samples must be deterministic across repeated reads
    sample_a = val_set[0]
    sample_b = val_set[0]
    assert torch.equal(sample_a["image"], sample_b["image"])
    assert torch.equal(sample_a["mask"], sample_b["mask"])


def test_create_dataset_splits_supports_disjoint_test_split(tmp_path):
    train_mod = _import_with_stubs(
        "train",
        [
            "yaml",
            "wandb",
            "matplotlib",
            "matplotlib.pyplot",
            "torchmetrics",
            "torchmetrics.classification",
        ],
    )
    image_dir, mask_dir = _make_synthetic_dir(tmp_path, count=20)

    train_set, val_set, test_set = train_mod.create_dataset_splits(
        image_dir=image_dir,
        mask_dir=mask_dir,
        val_percent=0.15,
        test_percent=0.15,
        augmentation=True,
        dilate_mask=True,
        seed=42,
    )

    assert test_set is not None
    assert len(train_set) == 14
    assert len(val_set) == 3
    assert len(test_set) == 3
    t_idx, v_idx, te_idx = (
        set(train_set.indices),
        set(val_set.indices),
        set(test_set.indices),
    )
    assert t_idx.isdisjoint(v_idx) and t_idx.isdisjoint(te_idx) and v_idx.isdisjoint(te_idx)
    assert t_idx | v_idx | te_idx == set(range(20))
    assert test_set.dataset.dilate_mask is False


def test_create_overlay_accepts_3d_single_channel_masks():
    eval_mod = _import_with_stubs(
        "evaluate",
        [
            "wandb",
            "matplotlib",
            "matplotlib.pyplot",
            "torchmetrics",
            "torchmetrics.classification",
        ],
    )
    image = np.zeros((16, 16, 3), dtype=np.float32)
    true_mask = np.zeros((1, 16, 16), dtype=np.float32)
    pred_mask = np.zeros((1, 16, 16), dtype=np.float32)
    true_mask[0, 0:4, 0:4] = 1.0
    pred_mask[0, 2:6, 2:6] = 1.0

    overlay = eval_mod.create_overlay(image, true_mask, pred_mask)
    assert overlay.shape == (16, 16, 3)
    assert overlay.min() >= 0.0 and overlay.max() <= 1.0
    assert overlay[0, 0, 1] == pytest.approx(0.2)  # true mask in green channel
    assert overlay[5, 5, 0] == pytest.approx(0.2)  # pred mask in red channel


def test_boundary_f1_cldice_and_threshold_sweep():
    eval_mod = _import_with_stubs(
        "evaluate",
        [
            "wandb",
            "matplotlib",
            "matplotlib.pyplot",
            "torchmetrics",
            "torchmetrics.classification",
        ],
    )
    true = torch.zeros((1, 1, 16, 16))
    true[0, 0, 8, 2:14] = 1.0

    # Shifted by 1 pixel -> 0 exact IoU, but 1.0 Boundary F1 with tolerance=2
    shifted = torch.zeros((1, 1, 16, 16))
    shifted[0, 0, 9, 2:14] = 1.0
    assert eval_mod.boundary_f1_score(shifted, true, tolerance=2) == pytest.approx(
        1.0, abs=1e-4
    )
    assert eval_mod.cldice_score(true, true) == pytest.approx(1.0, abs=1e-4)

    # Optimal threshold should separate positives (0.3) from negatives (0.1)
    probs = torch.full((1, 1, 8, 8), 0.1)
    targets = torch.zeros((1, 1, 8, 8))
    probs[0, 0, :2, :] = 0.3
    targets[0, 0, :2, :] = 1.0
    best_t, best_f1 = eval_mod.find_best_threshold(probs, targets)
    assert 0.1 <= best_t < 0.3
    assert best_f1 == pytest.approx(1.0)
