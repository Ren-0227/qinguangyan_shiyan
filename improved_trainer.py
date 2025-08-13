import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import random
import torchvision
import numpy as np
from tqdm import tqdm
import time
from pathlib import Path
from improved_model import ImprovedGenerator, SpectralNormDiscriminator, ImprovedPPOPolicy
from collections import defaultdict

class EyeSpecificLoss(nn.Module):
    """眼部特定的损失函数"""
    def __init__(self):
        super().__init__()
        # 预训练的眼部结构分割模型
        self.eye_seg_model = torchvision.models.segmentation.fcn_resnet50(
            pretrained=True
        ).to('cuda' if torch.cuda.is_available() else 'cpu')
        self.eye_seg_model.eval()
        
    def forward(self, fake, target):
        # 1. 血管网络保持损失
        vessel_loss = self._compute_vessel_loss(fake, target)
        
        # 2. 瞳孔形状保持损失
        pupil_loss = self._compute_pupil_loss(fake, target)
        
        # 3. 眼底结构保持损失
        structure_loss = self._compute_structure_loss(fake, target)
        
        return vessel_loss + pupil_loss + structure_loss
    
    def _compute_vessel_loss(self, fake, target):
        with torch.no_grad():
            fake_features = self.eye_seg_model(fake)['out']
            target_features = self.eye_seg_model(target)['out']
        return F.mse_loss(fake_features, target_features)
    
    def _compute_pupil_loss(self, fake, target):
        # 使用预训练模型提取瞳孔区域
        with torch.no_grad():
            fake_pupil = self.eye_seg_model(fake)['out'][:, 1:2]  # 假设第二个通道是瞳孔
            target_pupil = self.eye_seg_model(target)['out'][:, 1:2]
        return F.mse_loss(fake_pupil, target_pupil)
    
    def _compute_structure_loss(self, fake, target):
        # 计算眼底结构的保持损失
        with torch.no_grad():
            fake_structure = self.eye_seg_model(fake)['out'][:, 2:3]  # 假设第三个通道是眼底结构
            target_structure = self.eye_seg_model(target)['out'][:, 2:3]
        return F.mse_loss(fake_structure, target_structure)

class ImprovedRLPDBGANTrainer:
    def __init__(self, base_path, img_size=256, batch_size=4, use_gpu=True):
        # 设置设备
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        print(f"训练设备: {self.device}")
        
        # 初始化模型并移动到指定设备
        self.G = ImprovedGenerator().to(self.device)
        self.D = SpectralNormDiscriminator().to(self.device)
        self.policy = ImprovedPPOPolicy().to(self.device)
        
        # 优化器配置
        self.opt_G = optim.AdamW(self.G.parameters(), lr=2e-4, betas=(0.9, 0.999))
        self.opt_D = optim.AdamW(self.D.parameters(), lr=2e-4, betas=(0.9, 0.999))
        self.opt_P = optim.AdamW(self.policy.parameters(), lr=3e-5, betas=(0.9, 0.999))
        
        # 学习率调度器
        self.scheduler_G = CosineAnnealingWarmRestarts(self.opt_G, T_0=10, T_mult=2)
        self.scheduler_D = CosineAnnealingWarmRestarts(self.opt_D, T_0=10, T_mult=2)
        self.scheduler_P = CosineAnnealingWarmRestarts(self.opt_P, T_0=10, T_mult=2)
        
        # 混合精度训练 - 仅在GPU上启用
        self.scaler_G = GradScaler(enabled=self.device.type == 'cuda')
        self.scaler_D = GradScaler(enabled=self.device.type == 'cuda')
        
        # 训练参数
        self.gamma = 0.99  # PPO折扣因子
        self.lambd = 0.95  # GAE参数
        self.clip_epsilon = 0.2  # PPO裁剪参数
        self.ppo_epochs = 10  # PPO更新轮数
        self.gae_lambda = 0.95  # GAE lambda参数
        
        # 经验回放缓冲区
        self.replay_buffer = ReplayBuffer(capacity=10000)
        
        # 早停机制
        self.best_psnr = 0
        self.patience = 10
        self.patience_counter = 0
        
        # 渐进式训练
        self.current_resolution = 64
        self.target_resolution = img_size
        self.resolution_step = 32
        
        # 眼部特定损失
        self.eye_loss = EyeSpecificLoss().to(self.device)
        
    def train_epoch(self, epoch, dataloader):
        self.G.train()
        self.D.train()
        self.policy.train()
        
        total_g_loss = 0
        total_d_loss = 0
        total_ppo_loss = 0
        total_psnr = 0
        total_eye_loss = 0
        
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
        for batch_idx, batch in enumerate(progress_bar):
            # 设备转移
            blurred = batch['image'].to(self.device)
            target = batch['image'].to(self.device)
            cdr = batch['cdr'].to(self.device)
            
            # 生成器训练
            self.opt_G.zero_grad()
            with autocast(enabled=self.device.type == 'cuda'):
                fake = self.G(blurred)
                D_fake = self.D(blurred, fake)
                
                # 改进的损失函数
                g_loss = self._compute_generator_loss(fake, target, D_fake, cdr)
            
            self.scaler_G.scale(g_loss).backward()
            self.scaler_G.step(self.opt_G)
            self.scaler_G.update()
            
            # 判别器训练
            self.opt_D.zero_grad()
            with autocast(enabled=self.device.type == 'cuda'):
                D_real = self.D(blurred, target)
                D_fake = self.D(blurred, fake.detach())
                d_loss = self._compute_discriminator_loss(D_real, D_fake)
            
            self.scaler_D.scale(d_loss).backward()
            self.scaler_D.step(self.opt_D)
            self.scaler_D.update()
            
            # 强化学习更新
            if batch_idx % 4 == 0:
                ppo_loss = self._update_policy(blurred, target, fake)
                total_ppo_loss += ppo_loss
            
            # 计算指标
            with torch.no_grad():
                psnr_val = self._calculate_psnr(fake, target)
                eye_loss_val = self.eye_loss(fake, target)
                total_psnr += psnr_val
                total_eye_loss += eye_loss_val
            
            # 更新进度条
            progress_bar.set_postfix({
                'G_Loss': f'{g_loss.item():.4f}',
                'D_Loss': f'{d_loss.item():.4f}',
                'PPO_Loss': f'{ppo_loss:.4f}',
                'PSNR': f'{psnr_val:.2f}',
                'Eye_Loss': f'{eye_loss_val:.4f}'
            })
            
            # 存储经验
            self.replay_buffer.push(blurred, target, fake, psnr_val)
            
            # 检查是否需要更新分辨率
            if self.current_resolution < self.target_resolution:
                if psnr_val > 30:  # 当PSNR达到阈值时增加分辨率
                    self._increase_resolution()
        
        # 更新学习率
        self.scheduler_G.step()
        self.scheduler_D.step()
        self.scheduler_P.step()
        
        # 计算平均损失
        avg_g_loss = total_g_loss / len(dataloader)
        avg_d_loss = total_d_loss / len(dataloader)
        avg_ppo_loss = total_ppo_loss / (len(dataloader) // 4)
        avg_psnr = total_psnr / len(dataloader)
        avg_eye_loss = total_eye_loss / len(dataloader)
        
        # 早停检查
        if avg_psnr > self.best_psnr:
            self.best_psnr = avg_psnr
            self.patience_counter = 0
            self._save_checkpoint(epoch, is_best=True)
        else:
            self.patience_counter += 1
            if self.patience_counter >= self.patience:
                print("Early stopping triggered!")
                return True
        
        return False
    
    def _compute_generator_loss(self, fake, target, D_fake, cdr):
        # 重建损失
        l1_loss = nn.L1Loss()(fake, target) * 100
        
        # 对抗损失
        g_adv_loss = nn.BCEWithLogitsLoss()(D_fake, torch.ones_like(D_fake))
        
        # 感知损失
        perceptual_loss = self._compute_perceptual_loss(fake, target)
        
        # 眼部特定损失
        eye_specific_loss = self.eye_loss(fake, target)
        
        # CDR保持损失
        cdr_loss = self._compute_cdr_preserve_loss(fake, target, cdr)
        
        return (l1_loss + 0.1 * g_adv_loss + 0.1 * perceptual_loss + 
                0.3 * eye_specific_loss + 0.2 * cdr_loss)
    
    def _compute_cdr_preserve_loss(self, fake, target, cdr):
        """计算CDR保持损失"""
        # 使用预训练的CDR估计模型
        fake_cdr = self._estimate_cdr(fake)
        target_cdr = self._estimate_cdr(target)
        
        # 计算CDR差异
        cdr_diff = torch.abs(fake_cdr - target_cdr)
        return cdr_diff.mean()
    
    def _estimate_cdr(self, img):
        """估计CDR值（这里需要实现具体的CDR估计逻辑）"""
        # 这里应该使用预训练的CDR估计模型
        # 暂时返回一个简单的估计值
        return torch.mean(img, dim=[2, 3])
    
    def _calculate_cdr_error(self, fake, target, cdr):
        """计算CDR误差"""
        fake_cdr = self._estimate_cdr(fake)
        target_cdr = self._estimate_cdr(target)
        return torch.abs(fake_cdr - target_cdr).mean()
    
    def _compute_discriminator_loss(self, D_real, D_fake):
        real_loss = nn.BCEWithLogitsLoss()(D_real, torch.ones_like(D_real))
        fake_loss = nn.BCEWithLogitsLoss()(D_fake, torch.zeros_like(D_fake))
        return (real_loss + fake_loss) * 0.5
    
    def _update_policy(self, states, targets, actions):
        # 从经验回放中采样
        batch = self.replay_buffer.sample(32)
        states, targets, actions, rewards = batch
        
        # 计算优势
        advantages = self._compute_gae(rewards)
        
        # PPO更新
        total_loss = 0
        for _ in range(self.ppo_epochs):
            # 评估动作
            log_probs, values, entropy = self.policy.evaluate_actions(states, actions)
            
            # 计算比率
            ratio = torch.exp(log_probs - self.policy.old_log_probs)
            
            # PPO裁剪目标
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1-self.clip_epsilon, 1+self.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # 价值损失
            value_loss = 0.5 * (values - rewards).pow(2).mean()
            
            # 熵正则化
            entropy_loss = -0.01 * entropy.mean()
            
            # 总损失
            loss = policy_loss + value_loss + entropy_loss
            
            # 优化
            self.opt_P.zero_grad()
            loss.backward()
            self.opt_P.step()
            
            total_loss += loss.item()
        
        return total_loss / self.ppo_epochs
    
    def _compute_gae(self, rewards):
        values = self.policy.critic(rewards).detach()
        advantages = []
        gae = 0
        
        for r, v in zip(reversed(rewards), reversed(values)):
            delta = r + self.gamma * v - v
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages.insert(0, gae)
        
        return torch.tensor(advantages, device=self.device)
    
    def _compute_perceptual_loss(self, fake, target):
        # 使用预训练的VGG16特征
        vgg = torchvision.models.vgg16(pretrained=True).features[:16].to(self.device)
        vgg.eval()
        
        with torch.no_grad():
            fake_features = vgg(fake)
            target_features = vgg(target)
        
        return F.mse_loss(fake_features, target_features)
    
    def _calculate_psnr(self, fake, target):
        mse = F.mse_loss(fake, target)
        return 10 * torch.log10(1.0 / mse)
    
    def _calculate_ssim(self, fake, target):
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
    
    def _increase_resolution(self):
        self.current_resolution = min(self.current_resolution + self.resolution_step, 
                                   self.target_resolution)
        print(f"增加分辨率到: {self.current_resolution}x{self.current_resolution}")
        
        # 重新初始化数据加载器
        self._update_dataloader()
    
    def _save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'generator_state': self.G.state_dict(),
            'discriminator_state': self.D.state_dict(),
            'policy_state': self.policy.state_dict(),
            'optimizer_G': self.opt_G.state_dict(),
            'optimizer_D': self.opt_D.state_dict(),
            'optimizer_P': self.opt_P.state_dict(),
            'scheduler_G': self.scheduler_G.state_dict(),
            'scheduler_D': self.scheduler_D.state_dict(),
            'scheduler_P': self.scheduler_P.state_dict(),
            'best_psnr': self.best_psnr,
            'current_resolution': self.current_resolution
        }
        
        # 保存最新检查点
        torch.save(checkpoint, f'checkpoint_epoch_{epoch}.pth')
        
        # 如果是最佳模型，额外保存一份
        if is_best:
            torch.save(checkpoint, 'best_model.pth')

class ReplayBuffer:
    """经验回放缓冲区"""
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self, state, target, action, reward):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, target, action, reward)
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        state, target, action, reward = zip(*batch)
        return (torch.stack(state), torch.stack(target), 
                torch.stack(action), torch.stack(reward))
    
    def __len__(self):
        return len(self.buffer) 