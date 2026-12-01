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
