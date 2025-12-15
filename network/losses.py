"""
Enhanced loss functions for watermarking
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG features
    """
    def __init__(self, device):
        super(PerceptualLoss, self).__init__()
        # Use a pre-trained VGG model for feature extraction
        try:
            from torchvision import models
            vgg = models.vgg16(pretrained=True).features.to(device)
            self.feature_extractor = nn.Sequential(*list(vgg.children())[:16]).eval()
            for param in self.feature_extractor.parameters():
                param.requires_grad = False
        except:
            # Fallback if VGG not available
            self.feature_extractor = None
        
        self.mse_loss = nn.MSELoss()
    
    def forward(self, pred, target):
        if self.feature_extractor is None:
            return self.mse_loss(pred, target)
        
        pred_features = self.feature_extractor(pred)
        target_features = self.feature_extractor(target)
        return self.mse_loss(pred_features, target_features)


class SSIMLoss(nn.Module):
    """
    SSIM loss for better perceptual quality
    """
    def __init__(self, window_size=11):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
    
    def forward(self, pred, target):
        ssim_val = kornia.metrics.ssim(pred, target, window_size=self.window_size)
        return 1 - ssim_val.mean()


class EdgeLoss(nn.Module):
    """
    Edge-preserving loss to maintain image structure
    """
    def __init__(self):
        super(EdgeLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        # Sobel filters for edge detection
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        # Register as buffers so they move to the correct device automatically
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
    
    def get_edges(self, img):
        """Extract edges using Sobel operator"""
        # Convert to grayscale if needed
        if img.shape[1] == 3:
            gray = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
        else:
            gray = img
        
        # Ensure filters are on the same device as input
        sobel_x = self.sobel_x.to(img.device)
        sobel_y = self.sobel_y.to(img.device)
        
        edge_x = F.conv2d(gray, sobel_x.repeat(gray.shape[1], 1, 1, 1), padding=1, groups=gray.shape[1])
        edge_y = F.conv2d(gray, sobel_y.repeat(gray.shape[1], 1, 1, 1), padding=1, groups=gray.shape[1])
        edges = torch.sqrt(edge_x**2 + edge_y**2 + 1e-6)
        return edges
    
    def forward(self, pred, target):
        pred_edges = self.get_edges(pred)
        target_edges = self.get_edges(target)
        return self.mse_loss(pred_edges, target_edges)


class FrequencyLoss(nn.Module):
    """
    Frequency domain loss to reduce high-frequency artifacts
    """
    def __init__(self):
        super(FrequencyLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
    
    def forward(self, pred, target):
        # Apply DCT to get frequency domain
        # Simple approximation using FFT
        pred_fft = torch.fft.rfft2(pred, norm='ortho')
        target_fft = torch.fft.rfft2(target, norm='ortho')
        
        # Focus on low frequencies (more important for visual quality)
        pred_mag = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)
        
        return self.mse_loss(pred_mag, target_mag)


class CombinedLoss(nn.Module):
    """
    Combined loss function for watermarking with enhanced invisibility
    """
    def __init__(self, device, use_perceptual=True, use_ssim=True, use_edge=True, use_freq=False):
        super(CombinedLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.use_perceptual = use_perceptual
        self.use_ssim = use_ssim
        self.use_edge = use_edge
        self.use_freq = use_freq
        
        if use_perceptual:
            self.perceptual_loss = PerceptualLoss(device)
        if use_ssim:
            self.ssim_loss = SSIMLoss()
        if use_edge:
            self.edge_loss = EdgeLoss()
        if use_freq:
            self.freq_loss = FrequencyLoss()
    
    def encoder_loss(self, encoded, original):
        """Loss for encoder (image quality) with emphasis on invisibility"""
        # Base MSE loss
        loss = self.mse_loss(encoded, original)
        
        # SSIM loss - more weight for better perceptual quality
        if self.use_ssim:
            loss += 0.3 * self.ssim_loss(encoded, original)
        
        # Perceptual loss - more weight for better visual quality
        if self.use_perceptual:
            loss += 0.2 * self.perceptual_loss(encoded, original)
        
        # Edge-preserving loss - maintain image structure
        if self.use_edge:
            loss += 0.1 * self.edge_loss(encoded, original)
        
        # Frequency domain loss - reduce high-frequency artifacts
        if self.use_freq:
            loss += 0.05 * self.freq_loss(encoded, original)
        
        return loss
    
    def decoder_loss(self, decoded, message):
        """Loss for decoder (message recovery)"""
        # Use BCE for binary messages
        return self.bce_loss(decoded, message)


class AdaptiveLossWeights:
    """
    Adaptive loss weight adjustment during training
    """
    def __init__(self, initial_weights):
        self.weights = initial_weights.copy()
        self.history = {k: [] for k in initial_weights.keys()}
    
    def update(self, losses, epoch):
        """Update weights based on loss values"""
        # Simple adaptive strategy: increase weight if loss is high
        for key in self.weights:
            if key in losses:
                self.history[key].append(losses[key].item() if torch.is_tensor(losses[key]) else losses[key])
                
                # Adjust weight based on recent trend
                if len(self.history[key]) > 10:
                    recent_avg = sum(self.history[key][-10:]) / 10
                    older_avg = sum(self.history[key][-20:-10]) / 10 if len(self.history[key]) > 20 else recent_avg
                    
                    if recent_avg > older_avg * 1.1:  # Loss increasing
                        self.weights[key] *= 1.01
                    elif recent_avg < older_avg * 0.9:  # Loss decreasing
                        self.weights[key] *= 0.99
                    
                    # Clamp weights
                    self.weights[key] = max(0.1, min(10.0, self.weights[key]))
    
    def get_weights(self):
        return self.weights

