import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np

class AnatomyStructureLoss(nn.Module):
    """解剖结构保持损失"""
    def __init__(self):
        super().__init__()
        # 使用预训练的VGG特征
        vgg = models.vgg16(pretrained=True).features[:16].eval()
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        
    def forward(self, pred, target):
        # 提取特征
        pred_features = self.vgg(pred)
        target_features = self.vgg(target)
        
        # 计算特征差异
        return F.mse_loss(pred_features, target_features)

class VesselContinuityLoss(nn.Module):
    """血管网络连续性损失"""
    def __init__(self):
        super().__init__()
        # 方向检测卷积核
        self.direction_kernels = self._create_direction_kernels()
        
    def _create_direction_kernels(self):
        """创建8个方向的检测卷积核"""
        kernels = []
        for angle in range(0, 180, 22):  # 8个方向
            kernel = self._create_sobel_kernel(angle)
            kernels.append(kernel)
        return torch.stack(kernels)
    
    def _create_sobel_kernel(self, angle):
        """创建指定角度的Sobel核"""
        # 基础Sobel核
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        
        # 旋转
        theta = torch.tensor(angle * np.pi / 180.0)
        rot_matrix = torch.tensor([
            [torch.cos(theta), -torch.sin(theta)],
            [torch.sin(theta), torch.cos(theta)]
        ])
        
        # 应用旋转
        kernel = rot_matrix[0, 0] * sobel_x + rot_matrix[0, 1] * sobel_y
        return kernel.unsqueeze(0).unsqueeze(0)
    
    def forward(self, pred, target):
        device = pred.device
        self.direction_kernels = self.direction_kernels.to(device)
        
        # 计算方向响应
        pred_responses = []
        target_responses = []
        
        for kernel in self.direction_kernels:
            # 对每个通道分别计算
            pred_response = F.conv2d(pred, kernel.expand(3, -1, -1, -1), padding=1)
            target_response = F.conv2d(target, kernel.expand(3, -1, -1, -1), padding=1)
            
            pred_responses.append(pred_response)
            target_responses.append(target_response)
        
        # 计算最大响应
        pred_max = torch.max(torch.stack(pred_responses), dim=0)[0]
        target_max = torch.max(torch.stack(target_responses), dim=0)[0]
        
        # 计算连续性损失
        continuity_loss = F.mse_loss(pred_max, target_max)
        
        return continuity_loss

class GlaucomaFeatureLoss(nn.Module):
    """青光眼特征保持损失"""
    def __init__(self):
        super().__init__()
        # 杯盘比估计器
        self.cdr_estimator = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, pred, target, cdr_gt):
        # 估计杯盘比
        pred_cdr = self.cdr_estimator(pred)
        target_cdr = self.cdr_estimator(target)
        
        # 计算CDR误差
        cdr_loss = F.mse_loss(pred_cdr, target_cdr)
        
        # 计算与真实CDR的误差
        cdr_gt_loss = F.mse_loss(pred_cdr, cdr_gt)
        
        return cdr_loss + cdr_gt_loss

class ImageQualityLoss(nn.Module):
    """图像质量损失"""
    def __init__(self):
        super().__init__()
        # 使用预训练的VGG特征
        vgg = models.vgg16(pretrained=True).features[:16].eval()
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        
    def forward(self, pred, target):
        # 计算L1损失
        l1_loss = F.l1_loss(pred, target)
        
        # 计算感知损失
        pred_features = self.vgg(pred)
        target_features = self.vgg(target)
        perceptual_loss = F.mse_loss(pred_features, target_features)
        
        # 计算SSIM损失
        ssim_loss = 1 - self._ssim(pred, target)
        
        return l1_loss + 0.1 * perceptual_loss + 0.1 * ssim_loss
    
    def _ssim(self, x, y):
        """计算SSIM"""
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        mu_x = F.avg_pool2d(x, 3, stride=1, padding=1)
        mu_y = F.avg_pool2d(y, 3, stride=1, padding=1)
        
        mu_x_sq = mu_x.pow(2)
        mu_y_sq = mu_y.pow(2)
        mu_xy = mu_x * mu_y
        
        sigma_x_sq = F.avg_pool2d(x * x, 3, stride=1, padding=1) - mu_x_sq
        sigma_y_sq = F.avg_pool2d(y * y, 3, stride=1, padding=1) - mu_y_sq
        sigma_xy = F.avg_pool2d(x * y, 3, stride=1, padding=1) - mu_xy
        
        ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
                   ((mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2))
        
        return ssim_map.mean()

class MedicalDeblurLoss(nn.Module):
    """医学图像去模糊总损失"""
    def __init__(self):
        super().__init__()
        self.anatomy_loss = AnatomyStructureLoss()
        self.vessel_loss = VesselContinuityLoss()
        self.glaucoma_loss = GlaucomaFeatureLoss()
        self.quality_loss = ImageQualityLoss()
        
        # 自适应权重
        self.w1 = nn.Parameter(torch.tensor(1.0))  # 解剖结构损失权重
        self.w2 = nn.Parameter(torch.tensor(1.0))  # 血管连续性损失权重
        self.w3 = nn.Parameter(torch.tensor(1.0))  # 青光眼特征损失权重
        self.w4 = nn.Parameter(torch.tensor(1.0))  # 图像质量损失权重
        
    def forward(self, pred, target, cdr_gt):
        # 计算各项损失
        anatomy_loss = self.anatomy_loss(pred, target)
        vessel_loss = self.vessel_loss(pred, target)
        glaucoma_loss = self.glaucoma_loss(pred, target, cdr_gt)
        quality_loss = self.quality_loss(pred, target)
        
        # 自适应权重
        weights = F.softmax(torch.stack([self.w1, self.w2, self.w3, self.w4]), dim=0)
        
        # 总损失
        total_loss = (
            weights[0] * anatomy_loss +
            weights[1] * vessel_loss +
            weights[2] * glaucoma_loss +
            weights[3] * quality_loss
        )
        
        return {
            'total_loss': total_loss,
            'anatomy_loss': anatomy_loss,
            'vessel_loss': vessel_loss,
            'glaucoma_loss': glaucoma_loss,
            'quality_loss': quality_loss,
            'weights': weights
        } 