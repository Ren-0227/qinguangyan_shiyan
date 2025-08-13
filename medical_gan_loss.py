import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np
from scipy.special import j1

class PhysicalLoss(nn.Module):
    """物理模型损失"""
    def __init__(self):
        super().__init__()
        self.psf_size = 5
        self.register_buffer('psf', self._create_psf())
        
    def _create_psf(self):
        """创建点扩散函数"""
        x = torch.linspace(-self.psf_size//2, self.psf_size//2, self.psf_size)
        y = torch.linspace(-self.psf_size//2, self.psf_size//2, self.psf_size)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        
        # 计算Airy斑
        r = torch.sqrt(X**2 + Y**2)
        k = 2 * np.pi / 0.55e-6  # 光波长
        z = k * 2.8 * 5e-6 * r  # F数和像素大小
        
        # 使用scipy的j1函数
        z_np = z.cpu().numpy()
        j1_z = torch.from_numpy(j1(z_np)).to(z.device)
        psf = (2 * j1_z / z)**2
        psf = psf / psf.sum()
        
        return psf.unsqueeze(0).unsqueeze(0)
    
    def forward(self, pred, target):
        """计算物理模型损失"""
        # 对每个通道分别应用PSF
        psf = self.psf.expand(pred.size(1), -1, -1, -1)
        pred_blurred = F.conv2d(pred, psf, padding=self.psf_size//2, groups=pred.size(1))
        target_blurred = F.conv2d(target, psf, padding=self.psf_size//2, groups=target.size(1))
        
        # 计算模糊后的差异
        return F.mse_loss(pred_blurred, target_blurred)

class AnatomyLoss(nn.Module):
    """解剖结构保持损失"""
    def __init__(self):
        super().__init__()
        # 加载本地预训练的VGG16权重
        vgg = models.vgg16()
        vgg_weights = torch.load(r"C:\Users\91144\Desktop\qinguangyan\vgg16-397923af.pth")
        vgg.load_state_dict(vgg_weights)
        self.vgg = vgg.features[:16].eval()
        for param in self.vgg.parameters():
            param.requires_grad = False
        
    def forward(self, pred, target):
        # 提取特征
        pred_features = self.vgg(pred)
        target_features = self.vgg(target)
        
        # 计算特征差异
        return F.mse_loss(pred_features, target_features)

class VesselLoss(nn.Module):
    """血管网络保持损失"""
    def __init__(self):
        super().__init__()
        # 血管方向检测核
        self.register_buffer('direction_kernels', self._create_direction_kernels())
        
    def _create_direction_kernels(self):
        """创建方向检测核"""
        kernels = []
        for angle in range(0, 180, 45):
            kernel = torch.zeros(3, 3)
            if angle == 0:
                kernel[1, :] = 1
            elif angle == 45:
                kernel[0, 2] = kernel[1, 1] = kernel[2, 0] = 1
            elif angle == 90:
                kernel[:, 1] = 1
            else:  # 135
                kernel[0, 0] = kernel[1, 1] = kernel[2, 2] = 1
            kernels.append(kernel.unsqueeze(0).unsqueeze(0))
        return torch.cat(kernels, dim=0)
    
    def forward(self, pred, target):
        device = pred.device
        self.direction_kernels = self.direction_kernels.to(device)
        
        # 计算方向响应
        pred_responses = []
        target_responses = []
        
        for kernel in self.direction_kernels:
            # 对每个通道分别计算
            pred_response = F.conv2d(pred, kernel.expand(3, 1, -1, -1), padding=1, groups=3)
            target_response = F.conv2d(target, kernel.expand(3, 1, -1, -1), padding=1, groups=3)
            
            pred_responses.append(pred_response)
            target_responses.append(target_response)
        
        # 计算最大响应
        pred_max = torch.max(torch.stack(pred_responses), dim=0)[0]
        target_max = torch.max(torch.stack(target_responses), dim=0)[0]
        
        # 计算连续性损失
        continuity_loss = F.mse_loss(pred_max, target_max)
        
        return continuity_loss

class MedicalGANLoss(nn.Module):
    """医学图像去模糊GAN总损失"""
    def __init__(self):
        super(MedicalGANLoss, self).__init__()
        
        # 调整损失权重
        self.lambda_recon = 25.0  # 增加重建损失权重
        self.lambda_physical = 0.3  # 降低物理模型损失权重
        self.lambda_anatomy = 0.03  # 降低解剖结构损失权重
        self.lambda_vessel = 0.03  # 降低血管损失权重
        self.lambda_gan = 0.005  # 降低GAN损失权重
        
        # 初始化损失函数
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
        
        # 加载预训练的VGG16模型
        vgg = models.vgg16(pretrained=False)
        vgg.load_state_dict(torch.load('vgg16-397923af.pth'))
        self.vgg = nn.Sequential(*list(vgg.features)[:31]).eval()
        for param in self.vgg.parameters():
            param.requires_grad = False
            
    def forward(self, fake, target, real_pred=None, fake_pred=None):
        # 计算重建损失
        recon_loss = self.l1_loss(fake, target)
        
        # 计算物理模型损失
        physical_loss = self.calculate_physical_loss(fake, target)
        
        # 计算解剖结构损失
        anatomy_loss = self.calculate_anatomy_loss(fake, target)
        
        # 计算血管损失
        vessel_loss = self.calculate_vessel_loss(fake, target)
        
        # 计算GAN损失
        gan_loss = 0
        if real_pred is not None and fake_pred is not None:
            gan_loss = self.calculate_gan_loss(real_pred, fake_pred)
        
        # 计算总损失
        total_loss = (
            self.lambda_recon * recon_loss +
            self.lambda_physical * physical_loss +
            self.lambda_anatomy * anatomy_loss +
            self.lambda_vessel * vessel_loss +
            self.lambda_gan * gan_loss
        )
        
        return {
            'total_loss': total_loss,
            'recon_loss': recon_loss.item(),
            'physical_loss': physical_loss.item(),
            'anatomy_loss': anatomy_loss.item(),
            'vessel_loss': vessel_loss.item(),
            'gan_loss': gan_loss.item() if isinstance(gan_loss, torch.Tensor) else gan_loss
        }
        
    def calculate_physical_loss(self, fake, target):
        # 计算图像梯度
        fake_grad_x = torch.abs(fake[:, :, :, 1:] - fake[:, :, :, :-1])
        fake_grad_y = torch.abs(fake[:, :, 1:, :] - fake[:, :, :-1, :])
        target_grad_x = torch.abs(target[:, :, :, 1:] - target[:, :, :, :-1])
        target_grad_y = torch.abs(target[:, :, 1:, :] - target[:, :, :-1, :])
        
        # 计算梯度损失
        grad_loss = (
            self.mse_loss(fake_grad_x, target_grad_x) +
            self.mse_loss(fake_grad_y, target_grad_y)
        )
        
        return grad_loss
        
    def calculate_anatomy_loss(self, fake, target):
        # 提取VGG特征
        fake_features = self.vgg(fake)
        target_features = self.vgg(target)
        
        # 计算特征损失
        return self.mse_loss(fake_features, target_features)
        
    def calculate_vessel_loss(self, fake, target):
        # 使用Sobel算子提取血管特征
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3).to(fake.device)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3).to(fake.device)
        
        # 对每个通道应用Sobel算子
        fake_vessel_x = F.conv2d(fake, sobel_x.repeat(3, 1, 1, 1), padding=1, groups=3)
        fake_vessel_y = F.conv2d(fake, sobel_y.repeat(3, 1, 1, 1), padding=1, groups=3)
        target_vessel_x = F.conv2d(target, sobel_x.repeat(3, 1, 1, 1), padding=1, groups=3)
        target_vessel_y = F.conv2d(target, sobel_y.repeat(3, 1, 1, 1), padding=1, groups=3)
        
        # 计算血管特征损失
        vessel_loss = (
            self.mse_loss(fake_vessel_x, target_vessel_x) +
            self.mse_loss(fake_vessel_y, target_vessel_y)
        )
        
        return vessel_loss
        
    def calculate_gan_loss(self, real_pred, fake_pred):
        # 计算判别器损失
        real_loss = F.binary_cross_entropy_with_logits(real_pred, torch.ones_like(real_pred))
        fake_loss = F.binary_cross_entropy_with_logits(fake_pred, torch.zeros_like(fake_pred))
        
        return real_loss + fake_loss 