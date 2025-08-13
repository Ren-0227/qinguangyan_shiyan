import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, models
from pathlib import Path
import json
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import argparse
import cv2
import numpy as np
from improved_model import ImprovedGenerator, SpectralNormDiscriminator, ImprovedPPOPolicy, MedicalAttentionGAN
from improved_trainer import ImprovedRLPDBGANTrainer
from collections import defaultdict
import os
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import random
import sys
import torchvision.transforms.functional as TF
from torch.optim import Adam
from torch.cuda.amp import GradScaler
import torchvision.models as models
from torchvision.models import resnet50

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg_weights = torch.load(
            r"C:\Users\91144\Desktop\qinguangyan\vgg16-397923af.pth"
        )
        vgg = models.vgg16()
        vgg.load_state_dict(vgg_weights)
        self.vgg = vgg.features[:16].eval()
        for param in self.vgg.parameters():
            param.requires_grad = False
            
    def forward(self, x, y):
        x_features = self.vgg(x)
        y_features = self.vgg(y)
        return F.mse_loss(x_features, y_features)

class EyeSpecificLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # 使用预训练的眼部结构分割模型
        self.eye_seg_model = models.segmentation.fcn_resnet50(pretrained=True).eval()
        for param in self.eye_seg_model.parameters():
            param.requires_grad = False
            
    def forward(self, fake, target):
        # 确保输入在正确的设备上
        device = fake.device
        self.eye_seg_model = self.eye_seg_model.to(device)
        
        # 使用torch.no_grad()和try-except块来安全地计算损失
        try:
            with torch.no_grad():
                # 血管网络保持损失
                vessel_loss = self._compute_vessel_loss(fake, target)
                
                # 瞳孔形状保持损失
                pupil_loss = self._compute_pupil_loss(fake, target)
                
                # 眼底结构保持损失
                structure_loss = self._compute_structure_loss(fake, target)
                
                # 确保所有损失都在同一个设备上
                vessel_loss = vessel_loss.to(device)
                pupil_loss = pupil_loss.to(device)
                structure_loss = structure_loss.to(device)
                
                # 同步CUDA操作
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                
                return vessel_loss + pupil_loss + structure_loss
                
        except RuntimeError as e:
            print(f"Warning: Error in EyeSpecificLoss: {e}")
            # 返回一个默认损失值
            return torch.tensor(0.0, device=device, requires_grad=True)
    
    def _compute_vessel_loss(self, fake, target):
        with torch.no_grad():
            # 确保输入在正确的设备上
            device = fake.device
            self.eye_seg_model = self.eye_seg_model.to(device)
            
            # 使用try-except块来安全地计算特征
            try:
                fake_features = self.eye_seg_model(fake)['out']
                target_features = self.eye_seg_model(target)['out']
                
                # 同步CUDA操作
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                
                return F.mse_loss(fake_features, target_features)
            except RuntimeError as e:
                print(f"Warning: Error in vessel loss computation: {e}")
                return torch.tensor(0.0, device=device)
    
    def _compute_pupil_loss(self, fake, target):
        with torch.no_grad():
            device = fake.device
            self.eye_seg_model = self.eye_seg_model.to(device)
            
            try:
                fake_pupil = self.eye_seg_model(fake)['out'][:, 1:2]
                target_pupil = self.eye_seg_model(target)['out'][:, 1:2]
                
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                
                return F.mse_loss(fake_pupil, target_pupil)
            except RuntimeError as e:
                print(f"Warning: Error in pupil loss computation: {e}")
                return torch.tensor(0.0, device=device)
    
    def _compute_structure_loss(self, fake, target):
        with torch.no_grad():
            device = fake.device
            self.eye_seg_model = self.eye_seg_model.to(device)
            
            try:
                fake_structure = self.eye_seg_model(fake)['out'][:, 2:3]
                target_structure = self.eye_seg_model(target)['out'][:, 2:3]
                
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                
                return F.mse_loss(fake_structure, target_structure)
            except RuntimeError as e:
                print(f"Warning: Error in structure loss computation: {e}")
                return torch.tensor(0.0, device=device)

class MedicalRewardSystem:
    def __init__(self):
        # 临床指标权重
        self.metric_weights = {
            'cdr_error': 0.6,
            'vessel_continuity': 0.3,
            'anatomy_psnr': 0.1
        }
        
    def calculate_reward(self, generated, target, cdr_gt):
        # 解剖结构奖励
        seg_diff = self._structure_similarity(generated, target)
        
        # 血管连续性检测
        vessel_score = self._vessel_connectivity(generated)
        
        # CDR误差惩罚
        cdr_error = self._calculate_cdr_error(generated, target, cdr_gt)
        
        # 综合奖励
        reward = (
            self.metric_weights['cdr_error'] * (1 - cdr_error) +
            self.metric_weights['vessel_continuity'] * vessel_score +
            self.metric_weights['anatomy_psnr'] * seg_diff
        )
        return reward

    def _structure_similarity(self, img1, img2):
        """基于分割结果的结构相似性计算"""
        with torch.no_grad():
            mask1 = self.eye_seg_model(img1)['out']
            mask2 = self.eye_seg_model(img2)['out']
        return 1 - F.mse_loss(mask1, mask2)
    
    def _vessel_connectivity(self, img):
        """计算血管连续性得分"""
        with torch.no_grad():
            vessel_mask = self.eye_seg_model(img)['out'][:, 0:1]
            # 使用形态学操作检测血管断裂
            kernel = torch.ones(3, 3, device=img.device)
            dilated = F.max_pool2d(vessel_mask, kernel_size=3, stride=1, padding=1)
            eroded = -F.max_pool2d(-vessel_mask, kernel_size=3, stride=1, padding=1)
            breaks = torch.abs(dilated - eroded)
            return 1 - breaks.mean()
    
    def _calculate_cdr_error(self, generated, target, cdr_gt):
        """计算CDR误差"""
        with torch.no_grad():
            gen_cdr = self.cdr_estimator(generated)
            target_cdr = self.cdr_estimator(target)
            return torch.abs(gen_cdr - cdr_gt).mean()

class AdaptiveRewardBalancer:
    def __init__(self):
        self.metric_history = defaultdict(list)
        self.weights = {
            'cdr_error': 0.6,
            'vessel_break': 0.3,
            'anatomy_psnr': 0.1
        }
        
    def adjust_weights(self, current_metrics):
        # 自动调整指标权重
        for metric in ['cdr_error', 'vessel_break']:
            if current_metrics[metric] > np.median(self.metric_history[metric]):
                self.weights[metric] *= 1.1
            else:
                self.weights[metric] *= 0.9
            
            # 记录历史
            self.metric_history[metric].append(current_metrics[metric])
            if len(self.metric_history[metric]) > 100:
                self.metric_history[metric].pop(0)
        
        # 归一化权重
        total = sum(self.weights.values())
        for key in self.weights:
            self.weights[key] /= total

class Generator(nn.Module):
    """去模糊生成器 (U-Net架构)"""
    def __init__(self, in_channels=3, features=64):
        super().__init__()
        
        # 编码器部分
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, features, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features*2, 3, padding=1),
            nn.BatchNorm2d(features*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(features*2, features*4, 3, padding=1),
            nn.BatchNorm2d(features*4),
            nn.ReLU(inplace=True),
            nn.Conv2d(features*4, features*8, 3, padding=1),
            nn.BatchNorm2d(features*8),
            nn.ReLU(inplace=True)
        )
        
        # 动作处理层
        self.action_processor = nn.Sequential(
            nn.Linear(4, features*8),
            nn.ReLU(inplace=True),
            nn.Linear(features*8, features*8),
            nn.ReLU(inplace=True)
        )
        
        # 特征融合层
        self.fusion_layer = nn.Sequential(
            nn.Conv2d(features*8, features*8, 3, padding=1),
            nn.BatchNorm2d(features*8),
            nn.ReLU(inplace=True)
        )
        
        # 下采样
        self.down1 = nn.Sequential(
            nn.Conv2d(in_channels, features, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(features, features*2, 3, padding=1),
            nn.BatchNorm2d(features*2),
            nn.ReLU(inplace=True)
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(features*2, features*4, 3, padding=1),
            nn.BatchNorm2d(features*4),
            nn.ReLU(inplace=True)
        )
        self.down4 = nn.Sequential(
            nn.Conv2d(features*4, features*8, 3, padding=1),
            nn.BatchNorm2d(features*8),
            nn.ReLU(inplace=True)
        )
        
        # 瓶颈层
        self.bottleneck = nn.Sequential(
            nn.Conv2d(features*8, features*8, 3, padding=1),
            nn.BatchNorm2d(features*8),
            nn.ReLU(inplace=True)
        )
        
        # 上采样
        self.up1 = nn.Sequential(
            nn.Conv2d(features*16, features*4, 3, padding=1),
            nn.BatchNorm2d(features*4),
            nn.ReLU(inplace=True)
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(features*8, features*2, 3, padding=1),
            nn.BatchNorm2d(features*2),
            nn.ReLU(inplace=True)
        )
        self.up3 = nn.Sequential(
            nn.Conv2d(features*4, features, 3, padding=1),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True)
        )
        self.up4 = nn.Sequential(
            nn.Conv2d(features*2, 3, 3, padding=1),
            nn.Tanh()
        )
        
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x, action=None):
        if action is not None:
            # 提取特征
            features = self.encoder(x)
            
            # 处理动作
            batch_size = x.size(0)
            action_features = self.action_processor(action)
            
            # 调整特征维度
            h, w = features.size(2), features.size(3)
            action_features = action_features.view(batch_size, -1, 1, 1)
            action_features = F.interpolate(
                action_features, 
                size=(h, w), 
                mode='bilinear', 
                align_corners=True
            )
            
            # 特征融合
            features = features + action_features
            features = self.fusion_layer(features)
            
            # 继续生成过程
            d1 = self.down1(x)
            d2 = self.down2(self.pool(d1))
            d3 = self.down3(self.pool(d2))
            d4 = self.down4(self.pool(d3))
            
            bottleneck = self.bottleneck(self.pool(d4))
            bottleneck = bottleneck + action_features
            bottleneck = self.fusion_layer(bottleneck)
            
            u1 = self.upsample(bottleneck)
            u1 = torch.cat([u1, d4], dim=1)
            u1 = self.up1(u1)
            
            u2 = self.upsample(u1)
            u2 = torch.cat([u2, d3], dim=1)
            u2 = self.up2(u2)
            
            u3 = self.upsample(u2)
            u3 = torch.cat([u3, d2], dim=1)
            u3 = self.up3(u3)
            
            u4 = self.upsample(u3)
            u4 = torch.cat([u4, d1], dim=1)
            return self.up4(u4)
        else:
            # 常规生成过程
            d1 = self.down1(x)
            d2 = self.down2(self.pool(d1))
            d3 = self.down3(self.pool(d2))
            d4 = self.down4(self.pool(d3))
            
            bottleneck = self.bottleneck(self.pool(d4))
            
            u1 = self.upsample(bottleneck)
            u1 = torch.cat([u1, d4], dim=1)
            u1 = self.up1(u1)
            
            u2 = self.upsample(u1)
            u2 = torch.cat([u2, d3], dim=1)
            u2 = self.up2(u2)
            
            u3 = self.upsample(u2)
            u3 = torch.cat([u3, d2], dim=1)
            u3 = self.up3(u3)
            
            u4 = self.upsample(u3)
            u4 = torch.cat([u4, d1], dim=1)
            return self.up4(u4)

class ResidualBlock(nn.Module):
    """残差块"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        residual = x
        out = F.leaky_relu(self.bn1(self.conv1(x)), 0.2, inplace=True)
        out = self.bn2(self.conv2(out))
        out += residual
        return F.leaky_relu(out, 0.2, inplace=True)

class AttentionBlock(nn.Module):
    """注意力块"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels//8, 1)
        self.conv2 = nn.Conv2d(channels//8, channels, 1)
        self.bn = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        attention = F.avg_pool2d(x, x.size()[2:])
        attention = F.leaky_relu(self.conv1(attention), 0.2, inplace=True)
        attention = torch.sigmoid(self.conv2(attention))
        return x * attention

class Discriminator(nn.Module):
    """判别器 (PatchGAN)"""
    def __init__(self, in_channels=3, features=64):
        super().__init__()
        self.net = nn.Sequential(
            # 输入通道数：模糊图(3) + 生成图/清晰图(3)
            nn.Conv2d(in_channels*2, features, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(features, features*2, 4, stride=2, padding=1),
            nn.BatchNorm2d(features*2),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(features*2, features*4, 4, stride=2, padding=1),
            nn.BatchNorm2d(features*4),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(features*4, features*8, 4, stride=1, padding=1),
            nn.BatchNorm2d(features*8),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(features*8, 1, 4, stride=1, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x, y):
        return self.net(torch.cat([x, y], dim=1))

class SafeBlur:
    """安全的模糊处理（使用PyTorch原生函数）"""
    def __init__(self, kernel_size=9, sigma=(0.5, 3.0)):
        self.kernel_size = kernel_size
        self.sigma = sigma
        
    def __call__(self, img):
        sigma = random.uniform(*self.sigma)
        return TF.gaussian_blur(img, self.kernel_size, sigma)

class DeblurDataset(torch.utils.data.Dataset):
    def __init__(self, base_dir, img_size=256):
        super().__init__()
        self.base_dir = Path(base_dir)
        self.img_size = img_size
        
        # 加载数据索引，使用UTF-8编码
        try:
            with open(self.base_dir / "data_index.json", 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.records = data['records']
                print(f"成功加载 {len(self.records)} 条数据")
        except Exception as e:
            print(f"数据加载失败: {str(e)}")
            print("尝试使用其他编码方式...")
            try:
                with open(self.base_dir / "data_index.json", 'r', encoding='latin-1') as f:
                    data = json.load(f)
                self.records = data['records']
                print(f"使用 latin-1 编码成功加载 {len(self.records)} 条数据")
            except Exception as e2:
                print(f"使用 latin-1 编码加载失败: {str(e2)}")
                sys.exit(1)
        
        # 基础图像变换
        self.base_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # 训练集增强变换
        self.train_transform = transforms.Compose([
            transforms.Resize(img_size),
                transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            SafeBlur(kernel_size=9, sigma=(0.5, 3.0)),
                transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # 验证集划分
        self.train_size = int(0.9 * len(self.records))
        self.val_size = len(self.records) - self.train_size
        self.train_records, self.val_records = torch.utils.data.random_split(
            self.records, [self.train_size, self.val_size]
        )
        
        # 设置模式
        self.mode = 'train'
    
    def set_mode(self, mode):
        """设置数据集模式（训练/验证）"""
        assert mode in ['train', 'val']
        self.mode = mode

    def __len__(self):
        return len(self.train_records) if self.mode == 'train' else len(self.val_records)

    def __getitem__(self, idx):
        try:
            records = self.train_records if self.mode == 'train' else self.val_records
            record = records[idx]
            img_path = self.base_dir / record['image_path']
            
            if not img_path.exists():
                raise FileNotFoundError(f"图像文件不存在: {img_path}")
            
            with Image.open(img_path).convert('RGB') as img:
                # 确保图像大小一致
                img = transforms.Resize(self.img_size)(img)
                
                if self.mode == 'train':
                    # 训练集使用增强变换
                    blurred = self.train_transform(img)
                    target = self.base_transform(img)
                else:
                    # 验证集只使用基础变换
                    blurred = self.base_transform(img)
                    target = self.base_transform(img)
                
            return blurred, target
            
        except Exception as e:
            print(f"加载数据 {idx} 出错: {str(e)}")
            # 返回固定大小的随机张量
            dummy = torch.randn(3, self.img_size, self.img_size)
            return dummy, dummy

class GlaucomaAnatomyReward(nn.Module):
    def __init__(self):
        super().__init__()
        # 加载预训练的OCT特征提取器
        self.oct_fe = load_pretrained_oct_model() 
        # 初始化临床指标检测模块
        self.cdr_estimator = HTScoreModel()  # 基于H-T评分的CDR评估
        self.rnfl_detector = RNFLThicknessAnalyzer()  # RNFL厚度分析

    def forward(self, generated, target):
        # 多尺度结构相似性
        ms_ssim = self._multi_scale_ssim(generated, target)
        
        # 视杯视盘比(CDR)误差惩罚
        cdr_error = torch.abs(self.cdr_estimator(generated) - self.cdr_estimator(target))
        
        # RNFL连续性检测
        rnfl_continuity = self._calculate_rnfl_continuity(generated)
        
        # 黄斑区微结构保持
        macular_loss = self._macular_structure_similarity(generated, target)
        
        return 0.4*ms_ssim + 0.3*(1-cdr_error) + 0.2*rnfl_continuity + 0.1*macular_loss

    def _multi_scale_ssim(self, x, y):
        """多尺度结构相似性计算"""
        weights = [0.5, 0.25, 0.25]  # 不同尺度的权重
        scales = [1, 0.5, 0.25]      # 缩放比例
        
        total_ssim = 0
        for weight, scale in zip(weights, scales):
            if scale != 1:
                x_scaled = F.interpolate(x, scale_factor=scale, mode='bilinear', align_corners=True)
                y_scaled = F.interpolate(y, scale_factor=scale, mode='bilinear', align_corners=True)
            else:
                x_scaled, y_scaled = x, y
                
            ssim_val = calculate_ssim(x_scaled, y_scaled)
            total_ssim += weight * ssim_val
            
        return total_ssim

    def _calculate_rnfl_continuity(self, img):
        """计算RNFL连续性得分"""
        # 使用RNFL检测器分析厚度
        rnfl_map = self.rnfl_detector(img)
        
        # 计算连续性得分
        continuity_score = torch.mean(torch.abs(rnfl_map[:, :, 1:] - rnfl_map[:, :, :-1]))
        return 1 - continuity_score  # 转换为奖励值

    def _macular_structure_similarity(self, x, y):
        """计算黄斑区结构相似性"""
        # 提取黄斑区特征
        x_features = self.oct_fe(x)
        y_features = self.oct_fe(y)
        
        # 计算特征相似性
        similarity = F.cosine_similarity(x_features, y_features, dim=1)
        return similarity.mean()

class PolicyNetwork(nn.Module):
    """策略网络，用于生成动作（图像增强参数）"""
    def __init__(self, state_dim=512, action_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Tanh()  # 输出范围[-1,1]
        )
        
    def forward(self, state):
        return self.net(state)

class QNetwork(nn.Module):
    """Q网络，用于评估状态-动作对的价值"""
    def __init__(self, state_dim=512, action_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        return self.net(x)

class ExperienceReplay:
    """经验回放缓冲区"""
    def __init__(self, capacity=10000):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
        
    def push(self, state, action, reward, next_state):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state)
        self.position = (self.position + 1) % self.capacity
        
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state = zip(*batch)
        return (torch.stack(state), torch.stack(action), 
                torch.tensor(reward), torch.stack(next_state))
    
    def __len__(self):
        return len(self.buffer)

class RLDBGANTrainer:
    def __init__(self, base_path, img_size=256, batch_size=4):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"训练设备: {self.device}")
        
        # 初始化模型
        self.G = Generator().to(self.device)
        self.D = Discriminator().to(self.device)
        self.policy_net = PolicyNetwork().to(self.device)
        self.target_net = PolicyNetwork().to(self.device)
        self.q_net = QNetwork().to(self.device)
        self.target_q_net = QNetwork().to(self.device)
        
        # 同步目标网络
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        
        # 优化器
        self.opt_G = Adam(self.G.parameters(), lr=2e-4, betas=(0.5, 0.999))
        self.opt_D = Adam(self.D.parameters(), lr=2e-4, betas=(0.5, 0.999))
        self.opt_policy = Adam(self.policy_net.parameters(), lr=1e-4)
        self.opt_q = Adam(self.q_net.parameters(), lr=1e-4)
        
        # 损失函数
        self.adv_loss = nn.BCELoss()
        self.recon_loss = nn.L1Loss()
        
        # 经验回放
        self.memory = ExperienceReplay(capacity=10000)
        
        # 强化学习参数
        self.gamma = 0.99  # 折扣因子
        self.tau = 0.005   # 目标网络软更新参数
        self.epsilon = 1.0 # 探索率
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        
        # 数据加载
        dataset = DeblurDataset(base_path, img_size)
        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0
        )
        
        # 混合精度训练
        self.scaler_G = GradScaler()
        self.scaler_D = GradScaler()
        self.scaler_policy = GradScaler()
        self.scaler_q = GradScaler()
        
        # 训练状态
        self.best_psnr = 0
        self.early_stopping_counter = 0
        self.early_stopping_patience = 20
        
        # 奖励系统
        self.reward_system = GlaucomaAnatomyReward().to(self.device)
        self.reward_balancer = AdaptiveRewardBalancer()

    def get_state(self, image):
        """从图像中提取状态特征"""
        with torch.no_grad():
            features = self.G.encoder(image)
            return features.view(features.size(0), -1)

    def select_action(self, state):
        """选择动作（ε-贪婪策略）"""
        if random.random() < self.epsilon:
            return torch.randn(state.size(0), 4, device=self.device)
        with torch.no_grad():
            return self.policy_net(state)

    def update_target_networks(self):
        """软更新目标网络"""
        for target_param, param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        for target_param, param in zip(self.target_q_net.parameters(), self.q_net.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def compute_reward(self, generated, target):
        """计算综合奖励"""
        # 医学奖励
        medical_reward = self.reward_system(generated, target)
        
        # PSNR奖励
        psnr = calculate_psnr(generated, target)
        psnr_reward = torch.clamp(psnr / 30.0, 0, 1)  # 归一化到[0,1]
        
        # 结构相似性奖励
        ssim_reward = calculate_ssim(generated, target)
        
        # 组合奖励
        reward = (0.4 * medical_reward + 0.3 * psnr_reward + 0.3 * ssim_reward)
        
        # 更新奖励权重
        self.reward_balancer.adjust_weights({
            'cdr_error': medical_reward.item(),
            'vessel_break': ssim_reward.item(),
            'anatomy_psnr': psnr_reward.item()
        })
        
        return reward

    def train_epoch(self, epoch):
        self.G.train()
        self.D.train()
        self.policy_net.train()
        self.q_net.train()
        
        loop = tqdm(self.loader, desc=f"Epoch {epoch}")
        total_psnr = 0
        num_batches = 0
        
        for batch_idx, (blurred, target) in enumerate(loop):
            try:
                blurred = blurred.to(self.device)
                target = target.to(self.device)
                
                # 获取状态
                state = self.get_state(blurred)
                
                # 选择动作
                action = self.select_action(state)
                
                # 应用动作生成图像
                fake = self.G(blurred, action)
                
                # 计算奖励
                reward = self.compute_reward(fake, target)
                
                # 获取下一个状态
                next_state = self.get_state(fake)
                
                # 存储经验
                self.memory.push(state, action, reward, next_state)
                
                # 如果经验池足够大，开始训练
                if len(self.memory) > 1000:
                    # 采样经验
                    states, actions, rewards, next_states = self.memory.sample(32)
                    
                    # 计算Q值
                    current_q = self.q_net(states, actions)
                    
                    # 计算目标Q值
                    with torch.no_grad():
                        next_actions = self.target_net(next_states)
                        next_q = self.target_q_net(next_states, next_actions)
                        target_q = rewards + self.gamma * next_q
                    
                    # 更新Q网络
                    q_loss = F.mse_loss(current_q, target_q)
                    self.opt_q.zero_grad()
                    self.scaler_q.scale(q_loss).backward()
                    self.scaler_q.step(self.opt_q)
                    self.scaler_q.update()
                    
                    # 更新策略网络
                    policy_loss = -self.q_net(states, self.policy_net(states)).mean()
                    self.opt_policy.zero_grad()
                    self.scaler_policy.scale(policy_loss).backward()
                    self.scaler_policy.step(self.opt_policy)
                    self.scaler_policy.update()
                    
                    # 更新目标网络
                    self.update_target_networks()
                
                # 训练GAN
                # ======= 训练判别器 =======
                self.opt_D.zero_grad()
                real_pred = self.D(blurred, target)
                fake_pred = self.D(blurred, fake.detach())
                D_real_loss = self.adv_loss(real_pred, torch.ones_like(real_pred))
                D_fake_loss = self.adv_loss(fake_pred, torch.zeros_like(fake_pred))
                D_loss = (D_real_loss + D_fake_loss) * 0.5
                self.scaler_D.scale(D_loss).backward()
                self.scaler_D.step(self.opt_D)
                self.scaler_D.update()
                
                # ======= 训练生成器 =======
                self.opt_G.zero_grad()
                G_pred = self.D(blurred, fake)
                G_adv_loss = self.adv_loss(G_pred, torch.ones_like(G_pred))
                recon_loss = self.recon_loss(fake, target) * 100
                G_total_loss = G_adv_loss + recon_loss
                self.scaler_G.scale(G_total_loss).backward()
                self.scaler_G.step(self.opt_G)
                self.scaler_G.update()
                
                # 更新探索率
                self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
                
                # 计算PSNR
                with torch.no_grad():
                    psnr = calculate_psnr(fake, target)
                    total_psnr += psnr.item()
                    num_batches += 1
                
                # 更新进度条
                if batch_idx % 10 == 0:
                    loop.set_postfix(
                        D_loss=f"{D_loss.item():.4f}",
                        G_loss=f"{G_total_loss.item():.4f}",
                        Q_loss=f"{q_loss.item():.4f}",
                        Policy_loss=f"{policy_loss.item():.4f}",
                        Reward=f"{reward.mean().item():.4f}",
                        Epsilon=f"{self.epsilon:.4f}",
                        PSNR=f"{psnr.item():.2f}"
                    )
                    
            except Exception as e:
                print(f"批次 {batch_idx} 训练出错: {str(e)}")
                continue
        
        # 计算平均PSNR
        avg_psnr = total_psnr / num_batches
        print(f"\nEpoch {epoch} 平均PSNR: {avg_psnr:.2f}")
        
        # 保存最佳模型
        if avg_psnr > self.best_psnr:
            self.best_psnr = avg_psnr
            self.early_stopping_counter = 0
            torch.save({
                'G_state_dict': self.G.state_dict(),
                'D_state_dict': self.D.state_dict(),
                'policy_state_dict': self.policy_net.state_dict(),
                'q_state_dict': self.q_net.state_dict(),
                'best_psnr': self.best_psnr
            }, "RLDBGAN_best.pth")
            print(f"保存最佳模型，PSNR: {avg_psnr:.2f}")
        else:
            self.early_stopping_counter += 1
        
        # 每10个epoch保存检查点
        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'G_state_dict': self.G.state_dict(),
                'D_state_dict': self.D.state_dict(),
                'policy_state_dict': self.policy_net.state_dict(),
                'q_state_dict': self.q_net.state_dict(),
                'opt_G_state_dict': self.opt_G.state_dict(),
                'opt_D_state_dict': self.opt_D.state_dict(),
                'opt_policy_state_dict': self.opt_policy.state_dict(),
                'opt_q_state_dict': self.opt_q.state_dict(),
                'best_psnr': self.best_psnr,
                'epsilon': self.epsilon
            }, f"RLDBGAN_checkpoint_epoch{epoch}.pth")
            print(f"检查点已保存至 epoch{epoch}")
        
        return self.early_stopping_counter >= self.early_stopping_patience

    def train(self, num_epochs):
        """完整的训练循环"""
        for epoch in range(num_epochs):
            should_stop = self.train_epoch(epoch)
            if should_stop:
                print(f"早停触发！{self.early_stopping_patience} 个epoch没有改善")
                break
            torch.cuda.empty_cache()
        
        print("训练完成！")
        print(f"最佳PSNR: {self.best_psnr:.2f}")

def calculate_psnr(fake, target):
    mse = F.mse_loss(fake, target)
    return 10 * torch.log10(1.0 / mse)

def calculate_ssim(fake, target):
    """计算SSIM"""
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    mu1 = F.avg_pool2d(fake, 3, stride=1, padding=1)
    mu2 = F.avg_pool2d(target, 3, stride=1, padding=1)
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.avg_pool2d(fake * fake, 3, stride=1, padding=1) - mu1_sq
    sigma2_sq = F.avg_pool2d(target * target, 3, stride=1, padding=1) - mu2_sq
    sigma12 = F.avg_pool2d(fake * target, 3, stride=1, padding=1) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean()

def calculate_cdr_error(fake, target, cdr):
    """计算CDR误差"""
    # 这里需要实现具体的CDR误差计算逻辑
    # 暂时返回一个简单的估计值
    return torch.abs(fake.mean() - target.mean())

def visualize_results(generator, dataloader, device, epoch, save_dir):
    """可视化训练结果"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    generator.eval()
    with torch.no_grad():
        # 获取一批验证图像
        batch = next(iter(dataloader))
        blurred = batch[0].to(device)
        target = batch[1].to(device)
        
        # 生成去模糊图像
        fake = generator(blurred)
        
        # 转换为numpy数组
        blurred = blurred.cpu().numpy()
        target = target.cpu().numpy()
        fake = fake.cpu().numpy()
        
        # 创建图像网格
        plt.figure(figsize=(15, 5))
        for i in range(min(4, len(blurred))):
            # 原始模糊图像
            plt.subplot(3, 4, i+1)
            plt.imshow(blurred[i].transpose(1, 2, 0) * 0.5 + 0.5)
            plt.title('Blurred')
            plt.axis('off')
            
            # 生成图像
            plt.subplot(3, 4, i+5)
            plt.imshow(fake[i].transpose(1, 2, 0) * 0.5 + 0.5)
            plt.title('Generated')
            plt.axis('off')
            
            # 目标图像
            plt.subplot(3, 4, i+9)
            plt.imshow(target[i].transpose(1, 2, 0) * 0.5 + 0.5)
            plt.title('Target')
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_dir / f'results_epoch_{epoch+1}.png')
        plt.close()

def load_pretrained_oct_model():
    """加载预训练的OCT特征提取器"""
    model = models.resnet50(pretrained=True)
    # 修改最后一层以适应我们的任务
    model.fc = nn.Linear(model.fc.in_features, 512)
    return model

class HTScoreModel(nn.Module):
    """基于H-T评分的CDR评估模型"""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

class RNFLThicknessAnalyzer(nn.Module):
    """RNFL厚度分析器"""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.thickness_head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.features(x)
        thickness_map = self.thickness_head(features)
        return thickness_map

if __name__ == "__main__":
    # 检查CUDA是否可用
    if not torch.cuda.is_available():
        raise RuntimeError("此训练需要GPU支持，但未检测到可用的GPU。请确保：\n"
                         "1. 已安装NVIDIA显卡驱动\n"
                         "2. 已安装CUDA和cuDNN\n"
                         "3. 已安装GPU版本的PyTorch")
    
    # 显示GPU信息
    print(f"检测到GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"当前GPU内存使用: {torch.cuda.memory_allocated(0)/1024**2:.1f}MB")
    
    # 直接设置参数，不需要命令行输入
    class Args:
        def __init__(self):
            self.data_path = r"C:\Users\91144\Desktop\qinguangyan\archive_2\ORIGA"
            self.img_size = 256
            self.batch_size = 2  # 减小批次大小以避免OOM
            self.epochs = 200
            self.save_interval = 10
            self.save_dir = "results_yuanshi"
            # GPU相关参数
            self.use_gpu = True
            self.gpu_id = 0
            # 检查点相关参数
            self.resume = False
            self.checkpoint_path = None
    
    args = Args()
    print("\n训练配置:")
    print(f"使用数据路径: {args.data_path}")
    print(f"图像大小: {args.img_size}")
    print(f"批次大小: {args.batch_size}")
    print(f"训练轮数: {args.epochs}")
    print(f"保存间隔: {args.save_interval}")
    print(f"保存目录: {args.save_dir}")
    print(f"使用GPU: {torch.cuda.get_device_name(args.gpu_id)}")
    
    # 设置GPU
    torch.cuda.set_device(args.gpu_id)
    torch.backends.cudnn.benchmark = True  # 启用cuDNN自动调优
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 开始训练
    trainer = RLDBGANTrainer(args.data_path, args.img_size, args.batch_size)
    
    # 如果指定了检查点，则加载
    start_epoch = 0
    if args.resume and args.checkpoint_path:
        try:
            trainer.load_checkpoint(args.checkpoint_path)
            start_epoch = trainer.current_epoch + 1
            print(f"成功加载检查点，从epoch {start_epoch} 继续训练")
        except Exception as e:
            print(f"加载检查点失败: {str(e)}")
            print("从头开始训练")
    
    # 训练循环
    trainer.train(args.epochs) 