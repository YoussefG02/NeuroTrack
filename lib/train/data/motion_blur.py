"""
Synthetic Motion Blur for Robustness Training.
Based on BDTrack: simulates motion blur from fast drone movement.
Applied to templates during training to force feature invariance.
"""
import torch
import torch.nn.functional as F
import numpy as np
import math


def create_motion_blur_kernel(kernel_size, angle):
    """
    Create a directional motion blur kernel.

    Args:
        kernel_size: size of the kernel (odd number)
        angle: direction of blur in degrees (0-360)

    Returns:
        kernel: [1, 1, kernel_size, kernel_size] tensor
    """
    # Create a 1D line kernel
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2

    # Convert angle to radians
    angle_rad = math.radians(angle)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)

    # Draw a line through the center
    for i in range(kernel_size):
        offset = i - center
        x = int(round(center + offset * cos_a))
        y = int(round(center + offset * sin_a))
        if 0 <= x < kernel_size and 0 <= y < kernel_size:
            kernel[y, x] = 1.0

    # Normalize
    if kernel.sum() > 0:
        kernel /= kernel.sum()
    else:
        kernel[center, center] = 1.0

    return torch.from_numpy(kernel).unsqueeze(0).unsqueeze(0)  # [1, 1, K, K]


def apply_motion_blur(template_tensor, kernel_size_range=(5, 25), angle_range=(0, 360)):
    """
    Apply random directional motion blur to a batch of template images.

    Args:
        template_tensor: [B, 3, H, W] normalized tensor
        kernel_size_range: range for random kernel size
        angle_range: range for random blur angle

    Returns:
        blurred_tensor: [B, 3, H, W]
    """
    B, C, H, W = template_tensor.shape

    # Random parameters
    kernel_size = np.random.randint(kernel_size_range[0] // 2, kernel_size_range[1] // 2) * 2 + 1
    angle = np.random.uniform(angle_range[0], angle_range[1])

    # Create kernel
    kernel = create_motion_blur_kernel(kernel_size, angle).to(template_tensor.device)

    # Apply blur per channel (group convolution)
    padding = kernel_size // 2
    kernel_3ch = kernel.repeat(3, 1, 1, 1)  # [3, 1, K, K]
    blurred = F.conv2d(template_tensor, kernel_3ch, padding=padding, groups=3)

    return blurred
