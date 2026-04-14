"""
LF-SwinNet Swin Block Module
Simplified Swin Transformer block for local receptive field modeling
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .swin_utils import window_partition, window_reverse, WindowAttention


class MiniSwinBlock(nn.Module):
    """
    Simplified Swin Transformer block for local feature modeling.
    
    This block implements window-based multi-head self-attention with shifted windows,
    as in the original Swin Transformer, but in a simplified form suitable for
    our small receptive field deraining task.
    
    Key features:
    - Window-based attention (local receptive field)
    - Shifted window for cross-window connections
    - Residual connections for stable training
    - Layer normalization for numerical stability
    
    Args:
        dim (int): Number of input/output channels
        window_size (int): Size of the attention window. Default: 8
        shift_size (int): Size of the window shift. Default: 0 (no shift)
        num_heads (int): Number of attention heads. Default: 4
        qkv_bias (bool): Whether to use bias in QKV projection. Default: True
        attn_drop (float): Dropout rate for attention weights. Default: 0.0
        proj_drop (float): Dropout rate for output projection. Default: 0.0
        drop_path (float): Stochastic depth rate. Default: 0.0
    """
    
    def __init__(self, dim, window_size=8, shift_size=0, num_heads=4, 
                 qkv_bias=True, attn_drop=0., proj_drop=0., drop_path=0.):
        super().__init__()
        
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.num_heads = num_heads
        
        # Input normalization
        self.norm = nn.LayerNorm(dim)
        
        # Window attention
        self.attn = WindowAttention(
            dim=dim,
            window_size=(window_size, window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop
        )
        
        # Local convolution for additional feature enhancement
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1)
        )
        
        # Output normalization
        self.norm2 = nn.LayerNorm(dim)
        
        # Drop path (stochastic depth)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
    
    def forward(self, x):
        """
        Forward pass with window attention and local convolution.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
        
        Returns:
            Output tensor of shape (B, C, H, W)
        """
        B, C, H, W = x.shape
        shortcut = x
        
        # Ensure input is divisible by window_size
        # Pad if necessary
        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size

        if pad_r > 0 or pad_b > 0:
            # Pad both input and shortcut so residual addition matches shapes
            x = F.pad(x, (pad_l, pad_r, pad_t, pad_b))
            shortcut = F.pad(shortcut, (pad_l, pad_r, pad_t, pad_b))
            _, _, Hp, Wp = x.shape
        else:
            Hp, Wp = H, W

        # Residual connection (shapes now match)
        x = shortcut + self._window_attn(x, Hp, Wp)
        
        # Local convolution enhancement
        x = x + self.conv(x)
        
        # Remove padding if added
        if pad_r > 0 or pad_b > 0:
            x = x[:, :, :H, :W]
        
        return x
    
    def _window_attn(self, x, Hp, Wp):
        """
        Apply window attention with optional shift.
        
        Args:
            x: Input tensor of shape (B, C, Hp, Wp)
            Hp (int): Padded height
            Wp (int): Padded width
        
        Returns:
            Attention output
        """
        B, C, Hp, Wp = x.shape

        # Normalize
        x = x.permute(0, 2, 3, 1)  # B, Hp, Wp, C
        x = self.norm(x)

        attn_mask = None

        # If using shifted windows, create attention mask
        if self.shift_size > 0:
            # cyclic shift
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

            # create mask for attention
            img_mask = torch.zeros((1, Hp, Wp, 1), device=x.device)  # 1 Hp Wp 1
            h_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            # partition and compute mask windows
            mask_windows = window_partition(img_mask, self.window_size)  # nW, ws, ws, 1
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        else:
            # no shift
            attn_mask = None

        # Window partition
        x_windows = window_partition(x, self.window_size)  # (num_windows*B, window_size, window_size, C)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # (num_windows*B, N, C)

        # Window attention (pass mask if created)
        if attn_mask is not None:
            attn_windows = self.attn(x_windows, mask=attn_mask)  # (num_windows*B, N, C)
        else:
            attn_windows = self.attn(x_windows)

        # Window merge
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        x = window_reverse(attn_windows, self.window_size, Hp, Wp)  # B, Hp, Wp, C

        # Reverse cyclic shift if used
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        x = x.permute(0, 3, 1, 2)  # B, C, Hp, Wp

        return x


class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample.
    
    This is a regularization technique that randomly drops entire paths
    during training, similar to dropout but for residual connections.
    """
    
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0], 1, 1, 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # binarize
        output = x.div(keep_prob) * random_tensor
        
        return output


class SwinBlockGroup(nn.Module):
    """
    Group of Swin blocks with alternating shift sizes.
    
    This implements the pattern from Swin Transformer where consecutive
    blocks use shifted and non-shifted windows to enable cross-window
    information flow.
    
    Args:
        dim (int): Number of channels
        depth (int): Number of blocks in the group
        window_size (int): Window size
        num_heads (int): Number of attention heads
        drop_path (float): Drop path rate
    """
    
    def __init__(self, dim, depth=2, window_size=8, num_heads=4, drop_path=0.):
        super().__init__()
        
        # Build blocks with alternating shift
        self.blocks = nn.ModuleList()
        for i in range(depth):
            shift_size = 0 if i % 2 == 0 else window_size // 2
            self.blocks.append(
                MiniSwinBlock(
                    dim=dim,
                    window_size=window_size,
                    shift_size=shift_size,
                    num_heads=num_heads,
                    drop_path=drop_path
                )
            )
    
    def forward(self, x):
        """
        Apply blocks sequentially.
        
        Args:
            x: Input tensor
        
        Returns:
            Output tensor
        """
        for block in self.blocks:
            x = block(x)
        return x


class LocalEnhancementBlock(nn.Module):
    """
    Local enhancement block combining Swin attention and convolution.
    
    This is a more flexible block that can be used in either the
    high-frequency (rain) or low-frequency (background) branch.
    """
    
    def __init__(self, dim, window_size=8, num_heads=4, expansion=2):
        super().__init__()
        
        # Swin attention
        self.attn = MiniSwinBlock(
            dim=dim,
            window_size=window_size,
            shift_size=window_size // 2,
            num_heads=num_heads
        )
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim * expansion, 1),
            nn.GELU(),
            nn.Conv2d(dim * expansion, dim, 1)
        )
        
        # Layer norms
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
    
    def forward(self, x):
        """
        Forward with attention and FFN.
        """
        B, C, H, W = x.shape
        
        # Attention with residual
        x_norm = x.permute(0, 2, 3, 1)
        x_norm = self.norm1(x_norm).permute(0, 3, 1, 2)
        x = x + self.attn(x_norm)
        
        # FFN with residual
        x_norm = x.permute(0, 2, 3, 1)
        x_norm = self.norm2(x_norm).permute(0, 3, 1, 2)
        x = x + self.ffn(x_norm)
        
        return x