"""
LF-SwinNet Main Network
Local Frequency-aware Swin Network for Image Deraining
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .edge_attention import EdgeAttention
from .swin_block import MiniSwinBlock
from .fft_module import FFTModule


class DerainSwinNet(nn.Module):
    """
    Local Frequency-aware Swin Network for Image Deraining.
    
    This network combines spatial decomposition, local window attention,
    and frequency domain enhancement to effectively remove rain while
    preserving image details.
    
    Architecture:
    1. Shallow feature extraction
    2. Edge-guided spatial decomposition (rain + background)
    3. High-frequency branch: Swin Transformer for rain processing
    4. Low-frequency branch: Lightweight CNN for background refinement
    5. Feature fusion
    6. Residual reconstruction
    
    Key features:
    - Small receptive field (window_size=8)
    - Mathematical constraint: rain + background = input
    - Frequency domain enhancement
    - Residual learning for stability
    
    Args:
        in_channels (int): Number of input channels. Default: 3
        dim (int): Base feature dimension. Default: 64
        window_size (int): Size of Swin attention window. Default: 8
        num_heads (int): Number of attention heads. Default: 4
        num_swin_blocks (int): Number of Swin blocks. Default: 2
    """
    
    def __init__(self, in_channels=3, dim=64, window_size=8, num_heads=4, num_swin_blocks=2):
        super().__init__()
        
        self.in_channels = in_channels
        self.dim = dim
        self.window_size = window_size
        
        # ====================
        # 1. Shallow Feature Extraction
        # ====================
        self.head = nn.Conv2d(in_channels, dim, 3, padding=1)
        
        # ====================
        # 2. Edge-guided Spatial Decomposition
        # ====================
        self.edge_attention = EdgeAttention(in_channels=in_channels, hidden_channels=32)
        
        # ====================
        # 3. High-Frequency Branch (Rain) - Swin Transformer
        # ====================
        # Build Swin blocks with alternating shift
        self.swin_blocks = nn.ModuleList()
        for i in range(num_swin_blocks):
            shift_size = 0 if i % 2 == 0 else window_size // 2
            self.swin_blocks.append(
                MiniSwinBlock(
                    dim=dim,
                    window_size=window_size,
                    shift_size=shift_size,
                    num_heads=num_heads
                )
            )
        
        # Frequency domain enhancement
        self.fft_enhance = FFTModule(channels=dim, reduction=4)
        
        # ====================
        # 4. Low-Frequency Branch (Background) - Lightweight CNN
        # ====================
        self.bg_branch = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1)
        )
        
        # ====================
        # 5. Feature Fusion
        # ====================
        self.fusion = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1)
        )
        
        # ====================
        # 6. Reconstruction Head (Residual Learning)
        # ====================
        self.reconstruct = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 2, in_channels, 3, padding=1)
        )
    
    def forward(self, x):
        """
        Forward pass of the deraining network.
        
        Args:
            x: Input rainy image tensor of shape (B, C, H, W), range [0, 1]
        
        Returns:
            out: Derained image tensor of shape (B, C, H, W), range [0, 1]
            rain: Rain component tensor (for loss computation)
            mask: Attention mask tensor (for visualization/analysis)
        """
        B, C, H, W = x.shape
        
        # ====================
        # Step 1: Spatial Decomposition
        # ====================
        # Decompose into rain (high-freq) and background (low-freq) from EdgeAttention
        edge_rain, bg, mask = self.edge_attention(x)
        
        # ====================
        # Step 2: Feature Mapping
        # ====================
        # Map both components to feature space
        rain_feat = self.head(edge_rain)  # (B, dim, H, W)
        bg_feat = self.head(bg)      # (B, dim, H, W)
        
        # ====================
        # Step 3: High-Frequency Branch (Swin)
        # ====================
        # Process rain features through Swin blocks
        for swin_block in self.swin_blocks:
            rain_feat = swin_block(rain_feat)
        
        # Apply FFT enhancement
        rain_feat = rain_feat + 0.1 * self.fft_enhance(rain_feat)
        
        # ====================
        # Step 4: Low-Frequency Branch (CNN)
        # ====================
        # Process background features through lightweight CNN
        bg_feat = self.bg_branch(bg_feat)
        
        # ====================
        # Step 5: Feature Fusion
        # ====================
        # Concatenate and fuse features from both branches
        fused = torch.cat([rain_feat, bg_feat], dim=1)  # (B, dim*2, H, W)
        fused = self.fusion(fused)  # (B, dim, H, W)
        
        # ====================
        # Step 6: Residual Reconstruction
        # ====================
        # Predict residual (rain pattern to remove)
        residual = self.reconstruct(fused)
        
        # Reconstruct clean image: clean = input - residual
        out = x - residual
        
        # Ensure output is in valid range [0, 1]
        out = torch.clamp(out, 0.0, 1.0)
        
        # Return: (clean_image, predicted_residual, attention_mask)
        # Training expects second output to be the rain/residual used for sparsity loss
        return out, residual, mask
    
    def get_intermediate_features(self, x):
        """
        Get intermediate features for analysis/visualization.
        
        Args:
            x: Input image tensor
        
        Returns:
            Dictionary of intermediate features
        """
        edge_rain, bg, mask = self.edge_attention(x)
        rain_feat = self.head(edge_rain)
        bg_feat = self.head(bg)
        
        # Process through Swin blocks
        for i, swin_block in enumerate(self.swin_blocks):
            rain_feat = swin_block(rain_feat)
        
        # FFT enhancement
        rain_feat_enhanced = rain_feat + 0.1 * self.fft_enhance(rain_feat)
        
        # Background processing
        bg_feat = self.bg_branch(bg_feat)
        
        # Fusion
        fused = torch.cat([rain_feat_enhanced, bg_feat], dim=1)
        fused = self.fusion(fused)
        
        # Also include the predicted residual for analysis
        predicted_residual = self.reconstruct(fused)

        return {
            'edge_rain': edge_rain,
            'background': bg,
            'mask': mask,
            'predicted_residual': predicted_residual,
            'rain_feat': rain_feat,
            'bg_feat': bg_feat,
            'fused': fused
        }
    
    def get_attention_map(self, x):
        """
        Get the edge attention map for visualization.
        
        Args:
            x: Input image tensor
        
        Returns:
            Attention mask tensor
        """
        _, _, mask = self.edge_attention(x)
        return mask


class DerainSwinNetLite(nn.Module):
    """
    Lightweight version of DerainSwinNet for real-time applications.
    
    This version uses fewer channels and blocks for faster inference
    while maintaining good deraining performance.
    """
    
    def __init__(self, in_channels=3, dim=32, window_size=8):
        super().__init__()
        
        # Shallow features
        self.head = nn.Conv2d(in_channels, dim, 3, padding=1)
        
        # Edge decomposition
        self.edge = EdgeAttention(in_channels, hidden_channels=16)
        
        # Single Swin block for rain
        self.swin = MiniSwinBlock(dim, window_size=window_size, shift_size=window_size//2, num_heads=2)
        
        # Simple FFT
        self.fft = FFTModule(dim, reduction=2)
        
        # Background branch
        self.bg = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1)
        )
        
        # Fusion
        self.fusion = nn.Conv2d(dim * 2, dim, 1)
        
        # Reconstruction
        self.recon = nn.Conv2d(dim, in_channels, 3, padding=1)
    
    def forward(self, x):
        edge_rain, bg, mask = self.edge(x)

        rain_feat = self.head(edge_rain)
        bg_feat = self.head(bg)
        
        rain_feat = self.swin(rain_feat)
        rain_feat = rain_feat + 0.1 * self.fft(rain_feat)
        
        bg_feat = self.bg(bg_feat)
        
        fused = torch.cat([rain_feat, bg_feat], dim=1)
        fused = self.fusion(fused)
        
        residual = self.recon(fused)
        out = x - residual
        out = torch.clamp(out, 0.0, 1.0)

        return out, residual, mask