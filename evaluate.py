from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.classification import (
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryF1Score,
    BinaryJaccardIndex,
    BinaryPrecision,
    BinaryRecall,
)
from tqdm import tqdm
import wandb

# Local imports
from losses import binary_focal_loss, dice_loss, soft_cldice_loss


def boundary_f1_score(pred_binary, true_masks, tolerance=2, eps=1e-6):
    """Compute tolerance-based F1 score for thin structures (wrinkles, vessels).

    A predicted pixel counts as a true positive if a ground-truth pixel lies
    within `tolerance` pixels (L-inf / Chebyshev ball), and vice versa.
    """
    pred = pred_binary.unsqueeze(1) if pred_binary.dim() == 3 else pred_binary
    true = true_masks.unsqueeze(1) if true_masks.dim() == 3 else true_masks
    pred = (pred > 0.5).float()
    true = (true > 0.5).float()

    kernel = 2 * tolerance + 1
    dilated_true = F.max_pool2d(true, kernel_size=kernel, stride=1, padding=tolerance)
    dilated_pred = F.max_pool2d(pred, kernel_size=kernel, stride=1, padding=tolerance)

    tp_prec = (pred * dilated_true).sum()
    tp_rec = (true * dilated_pred).sum()
    pred_sum = pred.sum()
    true_sum = true.sum()

    if pred_sum == 0 and true_sum == 0:
        return 1.0
    precision = (tp_prec + eps) / (pred_sum + eps)
    recall = (tp_rec + eps) / (true_sum + eps)
    return (2.0 * precision * recall / (precision + recall + eps)).item()


def cldice_score(pred_binary, true_masks, iterations=3):
    """Compute centerline Dice (clDice) score in [0, 1]."""
    pred = (pred_binary > 0.5).float()
    true = (true_masks > 0.5).float()
    return float(1.0 - soft_cldice_loss(pred, true, iterations=iterations).item())


def find_best_threshold(probs, targets, thresholds=None):
    """Sweep probability thresholds and return (best_threshold, best_f1)."""
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.linspace(0.05, 0.95, 19)]
    probs_flat = probs.reshape(-1)
    targets_flat = (targets.reshape(-1) > 0.5).float()

    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in thresholds:
        preds = (probs_flat > thresh).float()
        tp = (preds * targets_flat).sum()
        denom = preds.sum() + targets_flat.sum()
        f1 = float((2.0 * tp / denom).item()) if denom > 0 else 1.0
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(thresh)
    return best_thresh, best_f1


@torch.inference_mode()
def evaluate(
    net,
    dataloader,
    device,
    amp=True,
    log_images=False,
    epoch=0,
    save_images=False,
    run_name=None,
    mode="val",
    threshold=0.5,
    boundary_tolerance=2,
):
    """
    Evaluates the performance of the model on the validation or test dataset.

    Args:
        net: PyTorch model.
        dataloader: DataLoader for the evaluation set.
        device: Device to run the model on (e.g., 'cuda' or 'cpu').
        amp: Use Automatic Mixed Precision (default: True).
        log_images: Whether to log validation images to W&B (default: False).
        epoch: Current training epoch (used for logging).
        save_images: Whether to save validation images locally (default: False).
        run_name: Name of the current run (used for saving images).
        mode: Mode of evaluation ('val' or 'test').
        threshold: Probability threshold for binarizing predictions (default: 0.5).
        boundary_tolerance: Pixel tolerance for Boundary F1 metric (default: 2).

    Returns:
        A dictionary of metrics (Precision, Recall, F1/Dice, AUC, PR-AUC, IoU,
        Boundary F1, clDice, and averaged losses).
    """
    net.eval()
    num_val_batches = len(dataloader)

    # Initialize metrics with proper device
    metrics = {
        "precision": BinaryPrecision().to(device),
        "recall": BinaryRecall().to(device),
        "f1": BinaryF1Score().to(device),  # BinaryF1Score is equivalent to Dice score
        "auc": BinaryAUROC().to(device),
        "pr_auc": BinaryAveragePrecision().to(device),
        "iou": BinaryJaccardIndex().to(device),
    }

    # Initialize loss and thin-structure metric tracking
    losses = {"dice_loss": 0.0, "focal_loss": 0.0, "combined_loss": 0.0}
    boundary_f1_total = 0.0
    cldice_total = 0.0

    # Create save directory if needed
    save_dir = None
    if save_images:
        run_name = run_name or wandb.run.name if wandb.run else "default_run"
        save_dir = Path(f"results/{mode}/{run_name}/epoch_{epoch}")
        save_dir.mkdir(parents=True, exist_ok=True)

    with torch.autocast(device.type if device.type != "mps" else "cpu", enabled=amp):
        for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"{mode} round")):
            images = batch["image"].to(device=device, dtype=torch.float32)
            true_masks = batch["mask"].to(device=device, dtype=torch.float32)

            # Forward pass
            pred_masks = net(images)  # Raw logits

            # Calculate losses separately
            focal_loss_val = binary_focal_loss(pred_masks, true_masks)
            dice_loss_val = dice_loss(torch.sigmoid(pred_masks), true_masks)

            # Update loss tracking
            losses["dice_loss"] += dice_loss_val.item()
            losses["focal_loss"] += focal_loss_val.item()
            losses["combined_loss"] += (focal_loss_val + dice_loss_val).item()

            # Get predictions for metrics
            pred_probs = torch.sigmoid(pred_masks)
            pred_binary = (pred_probs > threshold).float()

            # Update metrics
            for name, metric in metrics.items():
                if name in ("auc", "pr_auc"):
                    metric.update(pred_probs, true_masks.long())
                else:
                    metric.update(pred_binary, true_masks)

            boundary_f1_total += boundary_f1_score(
                pred_binary, true_masks, tolerance=boundary_tolerance
            )
            cldice_total += cldice_score(pred_binary, true_masks)

            # Handle image logging
            if (log_images or save_images) and batch_idx == 0:
                _log_images(
                    images,
                    true_masks,
                    pred_binary,
                    epoch,
                    mode,
                    save_dir,
                    log_images,
                    save_images,
                )

    # Compute final metrics
    results = {name: metric.compute().item() for name, metric in metrics.items()}
    results["boundary_f1"] = boundary_f1_total / num_val_batches
    results["cldice"] = cldice_total / num_val_batches

    # Add averaged losses
    for name, value in losses.items():
        results[name] = value / num_val_batches

    # Log to wandb if enabled
    if log_images:
        wandb.log({f"{mode}/{k}": v for k, v in results.items()})

    net.train()
    return results


def create_overlay(image, true_mask, pred_mask):
    """
    Create an overlay of the input image with true and predicted masks.

    Args:
        image: NumPy array of the input image (HWC, normalized to [0, 1]).
        true_mask: NumPy array of the true mask (HW or 1HW, binary).
        pred_mask: NumPy array of the predicted mask (HW or 1HW, binary).

    Returns:
        A NumPy array of the overlayed image.
    """
    true_mask = np.squeeze(true_mask)
    pred_mask = np.squeeze(pred_mask)

    true_mask_color = np.zeros_like(image)
    true_mask_color[:, :, 1] = true_mask  # Green channel for true mask

    pred_mask_color = np.zeros_like(image)
    pred_mask_color[:, :, 0] = pred_mask  # Red channel for predicted mask

    overlay = 0.6 * image + 0.2 * true_mask_color + 0.2 * pred_mask_color
    return np.clip(overlay, 0, 1)  # Ensure values are within [0, 1]


def save_image(image, path):
    """
    Save an image or mask as a PNG file.

    Args:
        image: NumPy array representing the image/mask.
        path: Path to save the image.
    """

    plt.imsave(path, image)


def _log_images(
    images, true_masks, pred_masks, epoch, mode, save_dir, log_wandb, save_local
):
    """Helper function to log/save validation images"""
    for i in range(min(len(images), 5)):  # Limit to 5 images
        img = images[i].cpu().permute(1, 2, 0).numpy()  # Convert to HWC
        denom = img.max() - img.min()
        img = (img - img.min()) / denom if denom > 0 else np.zeros_like(img)
        true_mask = true_masks[i].squeeze(0).cpu().numpy()
        pred_mask = pred_masks[i].squeeze(0).cpu().numpy()

        # Create overlay
        overlay_img = create_overlay(img, true_mask, pred_mask)

        if log_wandb:
            wandb.log(
                {
                    f"{mode}/Overlay_Image_{i}_Epoch_{epoch}": wandb.Image(
                        overlay_img,
                        caption=f"Overlay of Input, True Mask, and Prediction ({mode})",
                    )
                }
            )

        if save_local:
            plt.imsave(save_dir / f"overlay_{i}.png", overlay_img)
            np.save(save_dir / f"pred_mask_{i}.npy", pred_mask)
