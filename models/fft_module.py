"""
LF-SwinNet FFT Module
Frequency domain enhancement module for high-frequency rain component processing
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FFTModule(nn.Module):
    """
    Frequency domain enhancement module using Fast Fourier Transform.
    
    This module operates in the frequency domain to enhance or suppress
    specific frequency components. For deraining, we focus on enhancing
    the high-frequency details that may be lost during the rain removal process.
    
    The key improvement over naive FFT processing is the use of fftshift/ifftshift
    to center the low frequencies, which prevents edge artifacts.
    
    Args:
        channels (int): Number of input/output channels
        reduction (int): Channel reduction ratio for the gating mechanism. Default: 4
    """
    
    def __init__(self, channels, reduction=4):
        super().__init__()
        
        # Frequency gating network
        self.freq_gate = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()  # Output in [0, 1]
        )
        
        # Phase refinement (optional)
        self.phase_refine = nn.Conv2d(channels * 2, channels, 1, bias=False)
    
    def forward(self, x):
        """
        Apply frequency domain enhancement.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
        
        Returns:
            Enhanced tensor in spatial domain
        """
        B, C, H, W = x.shape
        
        # Store residual for skip connection
        residual = x
        
        # 🔥 Step 1: Apply FFT with shift (center low frequencies)
        # This prevents edge artifacts in the frequency domain
        F = torch.fft.fft2(x)
        F_shifted = torch.fft.fftshift(F)  # Shift zero-frequency to center
        
        # Get magnitude and phase
        magnitude = torch.abs(F_shifted)
        phase = torch.angle(F_shifted)

        # 🔥 Step 2: Learn frequency-domain weights
        # The gating network learns which frequencies to enhance/suppress
        weight = self.freq_gate(magnitude)

        # Apply gating to magnitude
        magnitude_enhanced = magnitude * weight

        # 🔥 Step 3: Recombine with original phase
        # Use torch.polar to construct complex spectrum robustly
        magnitude_enhanced = magnitude_enhanced.to(dtype=phase.dtype, device=phase.device)
        F_enhanced = torch.polar(magnitude_enhanced, phase)

        # 🔥 Step 4: Inverse FFT with reverse shift
        F_enhanced_shifted = torch.fft.ifftshift(F_enhanced)
        x_freq = torch.fft.ifft2(F_enhanced_shifted).real
        
        # Ensure output has correct shape and range
        x_freq = torch.clamp(x_freq, -1.0, 1.0)
        
        # 🔥 Step 5: Skip connection - add enhanced frequency component
        # Use small weight to prevent instability
        out = residual + 0.1 * x_freq
        
        return out
    
    def get_frequency_response(self, x):
        """
        Get the frequency response for visualization.
        
        Args:
            x: Input tensor
        
        Returns:
            magnitude: Magnitude spectrum
            phase: Phase spectrum
        """
        F = torch.fft.fft2(x)
        F_shifted = torch.fft.fftshift(F)
        
        magnitude = torch.abs(F_shifted)
        phase = torch.angle(F_shifted)
        
        return magnitude, phase


class AdaptiveFFTModule(nn.Module):
    """
    Adaptive FFT module with learnable frequency band selection.
    
    This version divides the frequency spectrum into bands and learns
    to weight each band adaptively.
    """
    
    def __init__(self, channels, num_bands=4):
        super().__init__()
        
        self.num_bands = num_bands
        
        # Learnable band weights
        self.band_weights = nn.Parameter(torch.ones(num_bands))
        
        # Refinement network
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1)
        )
    
    def forward(self, x):
        """
        Apply adaptive frequency band enhancement.
        """
        B, C, H, W = x.shape
        residual = x
        
        # FFT
        F = torch.fft.fft2(x)
        F_shifted = torch.fft.fftshift(F)
        
        magnitude = torch.abs(F_shifted)
        phase = torch.angle(F_shifted)
        
        # Create band masks (low to high frequency)
        # Distance from center in frequency domain
        freq_dist = self._get_freq_distance(H, W).to(x.device)
        
        # Apply adaptive band weighting
        enhanced_magnitude = magnitude.clone()
        for i in range(self.num_bands):
            # Create band mask
            band_mask = self._create_band_mask(freq_dist, i)
            enhanced_magnitude = enhanced_magnitude * (1 + self.band_weights[i] * band_mask)
        
        # Reconstruct using torch.polar for stability
        enhanced_magnitude = enhanced_magnitude.to(dtype=phase.dtype, device=phase.device)
        F_enhanced = torch.polar(enhanced_magnitude, phase)
        F_enhanced_shifted = torch.fft.ifftshift(F_enhanced)
        x_freq = torch.fft.ifft2(F_enhanced_shifted).real
        
        out = residual + 0.1 * x_freq
        out = self.refine(out)
        
        return out
    
    def _get_freq_distance(self, H, W):
        """Compute distance from center in frequency domain."""
        cy, cx = H // 2, W // 2
        y = torch.arange(H).float()
        x = torch.arange(W).float()
        Y, X = torch.meshgrid(y, x, indexing='ij')
        dist = torch.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
        return dist
    
    def _create_band_mask(self, freq_dist, band_idx):
        """Create a mask for a specific frequency band."""
        max_dist = freq_dist.max()
        band_width = max_dist / self.num_bands
        
        low = band_idx * band_width
        high = (band_idx + 1) * band_width
        
        mask = (freq_dist >= low) & (freq_dist < high)
        return mask.float()


class HighFreqEnhancement(nn.Module):
    """
    Specialized module for enhancing high-frequency components.
    Specifically designed for the rain (high-frequency) branch.
    """
    
    def __init__(self, channels):
        super().__init__()
        
        # High-pass filter in frequency domain
        self.highpass_gate = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x, cutoff_ratio=0.3):
        """
        Enhance high-frequency components.
        
        Args:
            x: Input tensor
            cutoff_ratio: Ratio of low frequencies to suppress (0-1)
        """
        B, C, H, W = x.shape
        residual = x
        
        # FFT
        F = torch.fft.fft2(x)
        F_shifted = torch.fft.fftshift(F)
        
        magnitude = torch.abs(F_shifted)
        phase = torch.angle(F_shifted)
        
        # Create high-pass mask
        freq_dist = self._get_freq_distance(H, W).to(x.device)
        max_dist = freq_dist.max()
        cutoff = cutoff_ratio * max_dist
        
        highpass_mask = (freq_dist > cutoff).float()
        
        # Apply high-pass and learned gating
        gate = self.highpass_gate(magnitude)
        enhanced_magnitude = magnitude * highpass_mask * gate
        
        # Reconstruct using torch.polar for numeric stability
        enhanced_magnitude = enhanced_magnitude.to(dtype=phase.dtype, device=phase.device)
        F_enhanced = torch.polar(enhanced_magnitude, phase)
        F_enhanced_shifted = torch.fft.ifftshift(F_enhanced)
        x_high = torch.fft.ifft2(F_enhanced_shifted).real
        
        # Add enhanced high frequencies back
        out = residual + 0.05 * x_high
        
        return out
    
    def _get_freq_distance(self, H, W):
        """Compute distance from center in frequency domain."""
        cy, cx = H // 2, W // 2
        y = torch.arange(H).float()
        x = torch.arange(W).float()
        Y, X = torch.meshgrid(y, x, indexing='ij')
        dist = torch.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
        return dist