"""
Spatial Cox Process Masking for Occlusion-Robust Training.
Based on ORTrack (CVPR 2025): simulates realistic occlusions using
inhomogeneous Poisson point process with bell-shaped intensity.
"""
import torch
import numpy as np


def generate_cox_mask(H, W, num_centers=1, sigma_range=(16, 48), max_mask_ratio=0.5):
    """
    Generate a spatial Cox process mask simulating realistic occlusion.

    Args:
        H, W: height and width of the template
        num_centers: number of occlusion centers
        sigma_range: range of Gaussian bandwidth for intensity function
        max_mask_ratio: maximum fraction of pixels to mask

    Returns:
        mask: tensor of shape [H, W] with 1 = masked, 0 = visible
    """
    mask = np.zeros((H, W), dtype=np.float32)

    for _ in range(num_centers):
        # Random center
        cx = np.random.randint(0, W)
        cy = np.random.randint(0, H)

        # Random bandwidth
        sigma = np.random.uniform(sigma_range[0], sigma_range[1])

        # Generate 2D Gaussian intensity function (bell-shaped)
        y_coords, x_coords = np.mgrid[0:H, 0:W]
        intensity = np.exp(-((x_coords - cx) ** 2 + (y_coords - cy) ** 2) / (2 * sigma ** 2))

        # Sample Bernoulli mask from intensity
        random_vals = np.random.random((H, W))
        mask = np.maximum(mask, (random_vals < intensity).astype(np.float32))

    # Clamp mask ratio
    mask_ratio = mask.sum() / (H * W)
    if mask_ratio > max_mask_ratio:
        # Randomly keep only max_mask_ratio fraction
        masked_indices = np.where(mask > 0)
        n_masked = len(masked_indices[0])
        n_keep = int(max_mask_ratio * H * W)
        if n_masked > n_keep:
            remove_idx = np.random.choice(n_masked, n_masked - n_keep, replace=False)
            mask[masked_indices[0][remove_idx], masked_indices[1][remove_idx]] = 0

    return torch.from_numpy(mask)


def apply_cox_mask(template_tensor, mask, mean_values=[0.485, 0.456, 0.406]):
    """
    Apply Cox process mask to template image tensor.
    Masked pixels are replaced with dataset mean color.

    Args:
        template_tensor: [B, 3, H, W] normalized tensor
        mask: [H, W] binary mask (1 = masked)

    Returns:
        masked_template: [B, 3, H, W]
    """
    B, C, H, W = template_tensor.shape
    mask = mask.to(template_tensor.device).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

    # Create mean color tensor
    mean = torch.tensor(mean_values, device=template_tensor.device).view(1, 3, 1, 1)

    # Apply mask: replace masked pixels with mean
    masked = template_tensor * (1 - mask) + mean * mask

    return masked
