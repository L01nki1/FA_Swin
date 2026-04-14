"""
LF-SwinNet Loss Functions
Complete loss functions for image deraining training
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientLoss(nn.Module):
    """
    Gradient loss to preserve edge and texture details.
    
    This loss computes the L1 difference between gradients of the predicted
    and ground truth images, encouraging the network to preserve sharp edges.
    
    Uses Sobel operators to compute horizontal and vertical gradients.
    """
    
    def __init__(self):
        super().__init__()
        
        # Sobel kernels for gradient computation
        kernel_x = torch.tensor([[-1., 0., 1.],
                                  [-2., 0., 2.],
                                  [-1., 0., 1.]], dtype=torch.float32)
        kernel_y = torch.tensor([[-1., -2., -1.],
                                  [ 0.,  0.,  0.],
                                  [ 1.,  2.,  1.]], dtype=torch.float32)
        
        # Register as buffers (not trainable)
        self.register_buffer('weight_x', kernel_x.view(1, 1, 3, 3))
        self.register_buffer('weight_y', kernel_y.view(1, 1, 3, 3))
    
    def forward(self, pred, gt):
        """
        Compute gradient loss between prediction and ground truth.
        
        Args:
            pred: Predicted image tensor (B, C, H, W)
            gt: Ground truth image tensor (B, C, H, W)
        
        Returns:
            Gradient L1 loss
        """
        loss = 0.0
        B, C, H, W = pred.shape
        
        # Compute gradients for each channel
        for c in range(C):
            pred_c = pred[:, c:c+1, :, :]
            gt_c = gt[:, c:c+1, :, :]
            
            # Horizontal gradients
            gx_pred = F.conv2d(pred_c, self.weight_x, padding=1)
            gx_gt = F.conv2d(gt_c, self.weight_x, padding=1)
            
            # Vertical gradients
            gy_pred = F.conv2d(pred_c, self.weight_y, padding=1)
            gy_gt = F.conv2d(gt_c, self.weight_y, padding=1)
            
            # L1 loss on gradients
            loss += F.l1_loss(gx_pred, gx_gt) + F.l1_loss(gy_pred, gy_gt)
        
        return loss / C


class FrequencyLoss(nn.Module):
    """
    Frequency domain loss to preserve high-frequency details.
    
    This loss operates in the Fourier domain, comparing the magnitude
    spectra of predicted and ground truth images. This helps prevent
    the "over-smoothing" problem common in image restoration.
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, pred, gt):
        """
        Compute frequency loss between prediction and ground truth.
        
        Args:
            pred: Predicted image tensor (B, C, H, W)
            gt: Ground truth image tensor (B, C, H, W)
        
        Returns:
            Frequency L1 loss
        """
        # Compute 2D FFT
        pred_fft = torch.fft.fft2(pred)
        gt_fft = torch.fft.fft2(gt)
        
        # Get magnitude spectra
        pred_mag = torch.abs(pred_fft)
        gt_mag = torch.abs(gt_fft)
        
        # L1 loss on magnitudes
        return F.l1_loss(pred_mag, gt_mag)


class SparsityLoss(nn.Module):
    """
    Sparsity loss for the rain layer.
    
    This loss encourages the rain component to be sparse, preventing
    the model from treating everything as rain. Rain typically occupies
    only a small portion of the image, so this is a reasonable prior.
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, rain_layer):
        """
        Compute sparsity loss on rain layer.
        
        Args:
            rain_layer: Rain component tensor (B, C, H, W)
        
        Returns:
            L1 norm of rain layer (encourages sparsity)
        """
        return torch.mean(torch.abs(rain_layer))


class TVLoss(nn.Module):
    """
    Total Variation loss for smoothness regularization.
    
    This loss encourages spatial smoothness in the output, which can
    help reduce artifacts and produce more natural-looking results.
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        """
        Compute total variation loss.
        
        Args:
            x: Input tensor (B, C, H, W)
        
        Returns:
            TV loss
        """
        B, C, H, W = x.shape
        
        # Horizontal differences
        diff_x = torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:])
        
        # Vertical differences
        diff_y = torch.abs(x[:, :, :-1, :] - x[:, :, 1:, :])
        
        return diff_x.mean() + diff_y.mean()


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG features.
    
    This loss compares high-level features extracted from a pre-trained
    VGG network, encouraging perceptual similarity rather than pixel-wise
    similarity.
    """
    
    def __init__(self):
        super().__init__()
        
        # Use VGG16 features (without classifier)
        self.use_vgg = False
        try:
            import torchvision
            try:
                # Newer torchvision versions provide typed weight enums
                from torchvision.models import vgg16, VGG16_Weights
                vgg_model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
            except Exception:
                # Fallback to older API
                vgg_model = torchvision.models.vgg16(pretrained=True)

            vgg = vgg_model.features
            self.vgg = nn.Sequential(*list(vgg.children())[:16])  # Up to conv4_3
            for param in self.vgg.parameters():
                param.requires_grad = False
            self.use_vgg = True
        except Exception as e:
            self.use_vgg = False
            print(f"Warning: Could not load VGG, perceptual loss disabled: {e}")
    
    def forward(self, pred, gt):
        """
        Compute perceptual loss.
        
        Args:
            pred: Predicted image tensor (B, C, H, W)
            gt: Ground truth image tensor (B, C, H, W)
        
        Returns:
            Perceptual loss
        """
        if not self.use_vgg:
            return torch.tensor(0.0, device=pred.device)
        
        # Repeat single channel to 3 channels if needed
        if pred.shape[1] == 1:
            pred = pred.repeat(1, 3, 1, 1)
            gt = gt.repeat(1, 3, 1, 1)
        
        # Extract features
        pred_feat = self.vgg(pred)
        gt_feat = self.vgg(gt)
        
        return F.mse_loss(pred_feat, gt_feat)


class TotalLoss(nn.Module):
    """
    Combined total loss for deraining.
    
    This loss combines multiple components:
    - L1 loss: Basic pixel-level reconstruction
    - Gradient loss: Edge preservation
    - Frequency loss: High-frequency detail preservation
    - Rain sparsity: Prevent over-detection of rain
    
    The weights can be adjusted to balance different objectives.
    """
    
    def __init__(self, lambda_l1=1.0, lambda_grad=0.05, lambda_freq=0.01, lambda_sparse=0.001):
        super().__init__()
        
        self.lambda_l1 = lambda_l1
        self.lambda_grad = lambda_grad
        self.lambda_freq = lambda_freq
        self.lambda_sparse = lambda_sparse
        
        # Individual loss components
        self.l1_loss = nn.L1Loss()
        self.grad_loss = GradientLoss()
        self.freq_loss = FrequencyLoss()
        self.sparse_loss = SparsityLoss()
    
    def forward(self, pred, gt, rain_layer):
        """
        Compute total combined loss.
        
        Args:
            pred: Predicted derained image (B, C, H, W)
            gt: Ground truth clean image (B, C, H, W)
            rain_layer: Rain component tensor (B, C, H, W)
        
        Returns:
            Total loss value
        """
        # Individual losses
        loss_l1 = self.l1_loss(pred, gt)
        loss_grad = self.grad_loss(pred, gt)
        loss_freq = self.freq_loss(pred, gt)
        loss_sparse = self.sparse_loss(rain_layer)
        
        # Combined loss
        total_loss = (
            self.lambda_l1 * loss_l1 +
            self.lambda_grad * loss_grad +
            self.lambda_freq * loss_freq +
            self.lambda_sparse * loss_sparse
        )
        
        return total_loss
    
    def compute_individual_losses(self, pred, gt, rain_layer):
        """
        Compute individual loss components for logging/analysis.
        
        Args:
            pred: Predicted image
            gt: Ground truth image
            rain_layer: Rain component
        
        Returns:
            Dictionary of individual losses
        """
        return {
            'l1': self.l1_loss(pred, gt).item(),
            'gradient': self.grad_loss(pred, gt).item(),
            'frequency': self.freq_loss(pred, gt).item(),
            'sparsity': self.sparse_loss(rain_layer).item()
        }