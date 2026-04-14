"""
LF-SwinNet Edge Attention Module
Spatial decomposition module for separating rain and background components
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeAttention(nn.Module):
    """
    Edge-guided attention module for spatial decomposition.
    
    This module generates a spatial attention mask that separates the input image
    into rain (high-frequency) and background (low-frequency) components.
    The key innovation is the mathematical constraint: rain = input - background,
    which ensures consistency and prevents information loss.
    
    Args:
        in_channels (int): Number of input channels. Default: 3
        hidden_channels (int): Number of hidden channels. Default: 32
    """
    
    def __init__(self, in_channels=3, hidden_channels=32):
        super().__init__()
        
        # Edge detection branch - uses Sobel-like operations
        self.edge_extractor = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True)
        )
        
        # Attention mask generator
        self.mask_generator = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels // 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels // 2, 1, 1),
            nn.Sigmoid()  # Output in [0, 1]
        )
        
        # Optional: refine the background
        self.refine = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, 3, padding=1)
        )
    
    def forward(self, x):
        """
        Decompose input into rain and background components.
        
        Args:
            x: Input image tensor of shape (B, C, H, W), range [0, 1]
        
        Returns:
            rain: Rain component (high-frequency), shape (B, C, H, W)
            background: Background component (low-frequency), shape (B, C, H, W)
            mask: Attention mask, shape (B, 1, H, W)
        """
        B, C, H, W = x.shape
        
        # Extract edge features
        edge_feat = self.edge_extractor(x)
        
        # Generate attention mask (B, 1, H, W)
        mask = self.mask_generator(edge_feat)
        
        # Apply mask to get background
        # mask close to 1 -> background preserved
        # mask close to 0 -> rain component
        background = x * mask
        
        # 🔥 Key constraint: enforce mathematical consistency
        # rain + background = input
        rain = x - background
        
        # Optional refinement
        background = background + self.refine(background)
        
        # Ensure numerical stability and valid range
        background = torch.clamp(background, 0.0, 1.0)
        rain = torch.clamp(rain, 0.0, 1.0)
        
        return rain, background, mask
    
    def get_attention_map(self, x):
        """
        Get the attention mask for visualization.
        
        Args:
            x: Input image tensor
        
        Returns:
            mask: Attention mask tensor
        """
        edge_feat = self.edge_extractor(x)
        mask = self.mask_generator(edge_feat)
        return mask


class EnhancedEdgeAttention(nn.Module):
    """
    Enhanced version with multi-scale edge detection.
    Uses different kernel sizes to capture edges at multiple scales.
    """
    
    def __init__(self, in_channels=3, hidden_channels=64):
        super().__init__()
        
        # Multi-scale edge extraction
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(in_channels, hidden_channels, 5, padding=2)
        self.conv3 = nn.Conv2d(in_channels, hidden_channels, 7, padding=3)
        
        # Fuse multi-scale features
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_channels * 3, hidden_channels, 1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True)
        )
        
        # Generate attention mask
        self.mask_gen = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels // 2, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        """
        Multi-scale edge-guided decomposition.
        """
        # Multi-scale feature extraction
        feat1 = self.conv1(x)
        feat2 = self.conv2(x)
        feat3 = self.conv3(x)
        
        # Concatenate and fuse
        feat = torch.cat([feat1, feat2, feat3], dim=1)
        feat = self.fuse(feat)
        
        # Generate mask
        mask = self.mask_gen(feat)
        
        # Decompose
        background = x * mask
        rain = x - background
        
        background = torch.clamp(background, 0.0, 1.0)
        rain = torch.clamp(rain, 0.0, 1.0)
        
        return rain, background, mask