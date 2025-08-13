import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np

class AnatomyAwareModule(nn.Module):
    """解剖结构感知模块"""
    def __init__(self, in_channels=3):
        super().__init__()
        # 使用预训练的眼部分割模型
        self.seg_net = models.segmentation.fcn_resnet50(pretrained=True)
        self.seg_net.eval()
        for param in self.seg_net.parameters():
            param.requires_grad = False
            
        # 多尺度特征提取
        self.feature_extractors = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            ) for _ in range(3)  # 3个尺度
        ])
        
        # 特征融合
        self.fusion = nn.Sequential(
            nn.Conv2d(64 * 3, 64, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        # 获取分割结果
        with torch.no_grad():
            seg_map = self.seg_net(x)['out']
        
        # 多尺度特征提取
        features = []
        for i, extractor in enumerate(self.feature_extractors):
            scale = 1.0 / (2 ** i)
            if scale != 1.0:
                scaled_x = F.interpolate(x, scale_factor=scale, mode='bilinear', align_corners=False)
            else:
                scaled_x = x
            features.append(extractor(scaled_x))
        
        # 调整特征图大小
        target_size = features[0].shape[2:]
        aligned_features = []
        for feat in features:
            if feat.shape[2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            aligned_features.append(feat)
        
        # 特征融合
        fused = torch.cat(aligned_features, dim=1)
        return self.fusion(fused), seg_map

class VesselContinuityModule(nn.Module):
    """血管网络连续性保持模块"""
    def __init__(self, in_channels=64):
        super().__init__()
        # 血管方向检测
        self.direction_detector = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 8, 1)  # 8个方向
        )
        
        # 连续性保持
        self.continuity_preserve = nn.Sequential(
            nn.Conv2d(in_channels + 8, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, in_channels, 1)
        )
        
    def forward(self, x):
        # 检测血管方向
        directions = self.direction_detector(x)
        
        # 计算方向响应
        direction_response = torch.max(directions, dim=1, keepdim=True)[0]
        
        # 保持连续性
        x = torch.cat([x, direction_response], dim=1)
        return self.continuity_preserve(x)

class GlaucomaFeatureModule(nn.Module):
    """青光眼特征保持模块"""
    def __init__(self, in_channels=64):
        super().__init__()
        # 杯盘比估计
        self.cdr_estimator = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        # 视神经保护
        self.nerve_protector = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, in_channels, 1)
        )
        
    def forward(self, x):
        # 估计杯盘比
        cdr = self.cdr_estimator(x)
        
        # 保护视神经区域
        protected = self.nerve_protector(x)
        
        return protected, cdr

class AdaptiveDeblurModule(nn.Module):
    """自适应去模糊模块"""
    def __init__(self, in_channels=64):
        super().__init__()
        # 区域自适应权重
        self.weight_generator = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        # 多尺度去模糊
        self.deblur_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, padding=1),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True)
            ) for _ in range(3)
        ])
        
        # 特征融合
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 3, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        # 生成区域权重
        weights = self.weight_generator(x)
        
        # 多尺度去模糊
        deblurred = []
        for block in self.deblur_blocks:
            deblurred.append(block(x))
        
        # 加权融合
        fused = torch.cat(deblurred, dim=1)
        return self.fusion(fused) * weights

class MedicalPriorModule(nn.Module):
    """医学先验知识引导模块"""
    def __init__(self, in_channels=64):
        super().__init__()
        # 青光眼诊断标准
        self.diagnosis_guide = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        # 图像质量标准
        self.quality_guide = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # 诊断引导
        diagnosis_guide = self.diagnosis_guide(x)
        
        # 质量引导
        quality_guide = self.quality_guide(x)
        
        return diagnosis_guide, quality_guide

class MedicalDeblurNet(nn.Module):
    """医学图像去模糊网络"""
    def __init__(self, in_channels=3):
        super().__init__()
        # 1. 解剖结构感知
        self.anatomy_aware = AnatomyAwareModule(in_channels)
        
        # 2. 血管网络连续性
        self.vessel_continuity = VesselContinuityModule()
        
        # 3. 青光眼特征保持
        self.glaucoma_preserve = GlaucomaFeatureModule()
        
        # 4. 自适应去模糊
        self.adaptive_deblur = AdaptiveDeblurModule()
        
        # 5. 医学先验知识
        self.medical_prior = MedicalPriorModule()
        
        # 输出层
        self.output = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, in_channels, 3, padding=1),
            nn.Tanh()
        )
        
    def forward(self, x):
        # 1. 解剖结构感知
        features, seg_map = self.anatomy_aware(x)
        
        # 2. 血管网络连续性
        features = self.vessel_continuity(features)
        
        # 3. 青光眼特征保持
        features, cdr = self.glaucoma_preserve(features)
        
        # 4. 自适应去模糊
        features = self.adaptive_deblur(features)
        
        # 5. 医学先验知识
        diagnosis_guide, quality_guide = self.medical_prior(features)
        
        # 输出
        output = self.output(features)
        
        return {
            'output': output,
            'seg_map': seg_map,
            'cdr': cdr,
            'diagnosis_guide': diagnosis_guide,
            'quality_guide': quality_guide
        } 