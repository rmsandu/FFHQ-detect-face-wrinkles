import torch
import torch.nn.functional as F


def binary_focal_loss(pred, target, alpha=0.9, gamma=1.0, roi_mask=None):
    """
    Numerically stable binary focal loss computed from raw logits.
    For y=1: -α(1-p)^γ log(p)
    For y=0: -(1-α)p^γ log(1-p)
    """
    pred = pred.unsqueeze(1) if pred.dim() == 3 else pred
    target = target.unsqueeze(1) if target.dim() == 3 else target

    assert (
        pred.shape == target.shape
    ), f"Shape mismatch: pred {pred.shape}, target {target.shape}"

    target = target.to(dtype=pred.dtype)
    bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    pt = torch.exp(-bce)
    alpha_t = torch.where(target == 1, alpha, 1.0 - alpha)
    focal_loss = alpha_t * ((1.0 - pt) ** gamma) * bce

    if roi_mask is not None:
        roi = roi_mask.unsqueeze(1) if roi_mask.dim() == 3 else roi_mask
        roi = (roi > 0).to(dtype=pred.dtype)
        denom = roi.sum().clamp_min(1.0)
        return (focal_loss * roi).sum() / denom

    return focal_loss.mean()


def dice_loss(pred, target, epsilon=1e-6, batch_dice=False, roi_mask=None):
    """
    Compute Dice loss between predicted probabilities and target masks.

    Args:
        pred: Already sigmoided predictions in [0, 1].
        target: Ground truth binary masks in {0, 1}.
        epsilon: Smoothing constant to avoid division by zero.
        batch_dice: If True, compute micro/batch-level Dice across the entire batch
            to stabilize gradients when individual images have empty masks.
        roi_mask: Optional binary ROI mask restricting loss to valid pixels.
    """
    pred = pred.unsqueeze(1) if pred.dim() == 3 else pred
    target = target.unsqueeze(1) if target.dim() == 3 else target

    if roi_mask is not None:
        roi = roi_mask.unsqueeze(1) if roi_mask.dim() == 3 else roi_mask
        roi = (roi > 0).to(dtype=pred.dtype)
        pred = pred * roi
        target = target * roi

    if batch_dice:
        pred_flat = pred.reshape(-1)
        target_flat = target.reshape(-1)
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        dice = (2.0 * intersection + epsilon) / (union + epsilon)
        return 1.0 - dice

    pred_flat = pred.reshape(pred.size(0), -1)
    target_flat = target.reshape(target.size(0), -1)
    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
    dice = (2.0 * intersection + epsilon) / (union + epsilon)
    return 1.0 - dice.mean()


def _soft_erode(img):
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img):
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def _soft_open(img):
    return _soft_dilate(_soft_erode(img))


def soft_skel(img, iterations=3):
    """Differentiable morphological soft-skeletonization (Shit et al., CVPR 2021)."""
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iterations):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice_loss(pred, target, iterations=3, smooth=1e-6):
    """
    Soft centerline Dice (clDice) loss for topology-preserving thin-structure
    segmentation (wrinkles, retinal/coronary vessels, etc.).

    Args:
        pred: Sigmoided probabilities in [0, 1], shape (B, 1, H, W) or (B, H, W).
        target: Binary target masks in {0, 1}, matching shape.
        iterations: Number of soft-skeletonization iterations.
        smooth: Smoothing constant.
    """
    pred = pred.unsqueeze(1) if pred.dim() == 3 else pred
    target = target.unsqueeze(1) if target.dim() == 3 else target
    target = target.to(dtype=pred.dtype)

    skel_pred = soft_skel(pred, iterations)
    skel_true = soft_skel(target, iterations)

    tprec = ((skel_pred * target).sum(dim=(1, 2, 3)) + smooth) / (
        skel_pred.sum(dim=(1, 2, 3)) + smooth
    )
    tsens = ((skel_true * pred).sum(dim=(1, 2, 3)) + smooth) / (
        skel_true.sum(dim=(1, 2, 3)) + smooth
    )
    cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + smooth)
    return 1.0 - cl_dice.mean()
