import numpy as np

def mean_frames(image):
    """N x H x W (oldest first) or H x W."""
    return image.mean(axis=0, dtype=np.float32) if image.ndim == 3 else image.astype(np.float32)
