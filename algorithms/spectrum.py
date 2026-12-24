import numpy as np

def spectrum(image):
    """Single frame. Spectrum coordinates are frequency bins."""
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(image))))
