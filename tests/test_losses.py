import pytest
import torch

from losses import binary_focal_loss, dice_loss, soft_cldice_loss


def test_dice_loss_perfect_overlap_is_near_zero():
    pred = torch.ones(2, 1, 8, 8)
    target = torch.ones(2, 1, 8, 8)
    loss = dice_loss(pred, target)
    assert loss.item() < 1e-4


def test_dice_loss_no_overlap_is_near_one():
    pred = torch.zeros(2, 1, 8, 8)
    target = torch.ones(2, 1, 8, 8)
    loss = dice_loss(pred, target)
    assert loss.item() > 0.99


def test_dice_loss_accepts_3d_input():
    pred = torch.ones(2, 8, 8)
    target = torch.ones(2, 8, 8)
    loss = dice_loss(pred, target)
    assert loss.dim() == 0


def test_dice_loss_batch_dice_handles_empty_image_in_batch():
    pred = torch.zeros(2, 1, 8, 8)
    target = torch.zeros(2, 1, 8, 8)
    # Image 0 has a wrinkle; image 1 is empty with a tiny false positive
    pred[0, 0, 2:4, :] = 1.0
    target[0, 0, 2:4, :] = 1.0
    pred[1, 0, 0, 0] = 0.1

    batch_loss = dice_loss(pred, target, batch_dice=True)
    per_image_loss = dice_loss(pred, target, batch_dice=False)
    assert batch_loss.item() < per_image_loss.item()
    assert batch_loss.item() < 0.05


def test_losses_respect_roi_mask():
    logits = torch.full((1, 1, 8, 8), -10.0)
    target = torch.zeros((1, 1, 8, 8))
    # Put a massive error outside the ROI
    logits[0, 0, 6:, :] = 10.0
    roi = torch.zeros((1, 1, 8, 8))
    roi[0, 0, :4, :] = 1.0

    focal_roi = binary_focal_loss(logits, target, roi_mask=roi)
    focal_full = binary_focal_loss(logits, target)
    assert focal_roi.item() < 1e-3
    assert focal_roi.item() < focal_full.item()


def test_binary_focal_loss_lower_for_correct_confident_predictions():
    target = torch.ones(4, 1, 8, 8)
    confident_correct_logits = torch.full((4, 1, 8, 8), 10.0)
    confident_wrong_logits = torch.full((4, 1, 8, 8), -10.0)

    correct_loss = binary_focal_loss(confident_correct_logits, target)
    wrong_loss = binary_focal_loss(confident_wrong_logits, target)

    assert correct_loss.item() < wrong_loss.item()


def test_binary_focal_loss_is_finite_for_extreme_logits():
    target = torch.zeros(2, 1, 8, 8)
    target[:, :, :4, :] = 1.0
    extreme_logits = torch.full((2, 1, 8, 8), 50.0, requires_grad=True)
    loss = binary_focal_loss(extreme_logits, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(extreme_logits.grad).all()


def test_binary_focal_loss_accepts_3d_input():
    logits = torch.zeros(4, 8, 8)
    target = torch.zeros(4, 8, 8)
    loss = binary_focal_loss(logits, target)
    assert loss.dim() == 0


def test_binary_focal_loss_raises_on_shape_mismatch():
    logits = torch.zeros(4, 1, 8, 8)
    target = torch.zeros(4, 1, 4, 4)
    with pytest.raises(AssertionError):
        binary_focal_loss(logits, target)


def test_soft_cldice_loss_perfect_and_disjoint_and_differentiable():
    target = torch.zeros(1, 1, 16, 16)
    target[0, 0, 8, 2:14] = 1.0  # 1-px horizontal curvilinear line

    perfect_loss = soft_cldice_loss(target.clone(), target)
    assert perfect_loss.item() < 1e-4

    pred_wrong = torch.zeros(1, 1, 16, 16, requires_grad=True)
    wrong_loss = soft_cldice_loss(pred_wrong, target)
    assert wrong_loss.item() > 0.99
    wrong_loss.backward()
    assert pred_wrong.grad is not None and torch.isfinite(pred_wrong.grad).all()
