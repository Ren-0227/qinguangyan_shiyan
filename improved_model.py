import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
from torchvision import models

class EyeAttention(nn.Module):
    """眼部特定注意力模块"""
    def __init__(self, in_channels):
        super().__init__()
        # 瞳孔区域注意力
        self.pupil_attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels//4, 1),
            nn.BatchNorm2d(in_channels//4),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels//4, 1, 1),
            nn.Sigmoid()
        )
        # 血管网络注意力
        self.vessel_attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels//4, 1),
            nn.BatchNorm2d(in_channels//4),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels//4, 1, 1),
            nn.Sigmoid()
        )
        # 添加通道融合层
        self.fusion = nn.Conv2d(2, 1, 1)
        
    def forward(self, x):
        # 分别计算瞳孔和血管的注意力图
        pupil_map = self.pupil_attention(x)
        vessel_map = self.vessel_attention(x)
        
        # 将两个注意力图拼接
        attention_maps = torch.cat([pupil_map, vessel_map], dim=1)
        
        # 融合两个注意力图
        attention = self.fusion(attention_maps)
        
        # 应用注意力
        return x * attention

class SelfAttention(nn.Module):
    """自注意力模块"""
    def __init__(self, in_channels):
        super().__init__()
        self.query = nn.Conv2d(in_channels, in_channels//8, 1)
        self.key = nn.Conv2d(in_channels, in_channels//8, 1)
        self.value = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        batch_size, C, H, W = x.size()
        
        # 计算注意力图
        q = self.query(x).view(batch_size, -1, H*W).permute(0, 2, 1)
        k = self.key(x).view(batch_size, -1, H*W)
        v = self.value(x).view(batch_size, -1, H*W)
        
        attention = torch.bmm(q, k)
        attention = F.softmax(attention, dim=-1)
        
        out = torch.bmm(v, attention.permute(0, 2, 1))
        out = out.view(batch_size, C, H, W)
        
        return self.gamma * out + x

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
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)

class StructurePreserveBlock(nn.Module):
    """保持眼部结构的模块"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        # 添加边缘保持
        self.edge_conv = nn.Conv2d(channels, channels, 3, padding=1)
        
    def forward(self, x):
        # 提取边缘信息
        edge = self.edge_conv(x)
        edge = F.relu(edge)
        
        # 主路径
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        # 结合边缘信息
        return F.relu(out + edge)

class ImprovedGenerator(nn.Module):
    """改进的去模糊生成器 (U-Net架构 + 注意力机制)"""
    def __init__(self, in_channels=3, features=64):
        super().__init__()
        self.use_checkpointing = False  # 添加梯度检查点标志
        
        # 编码器
        self.down1 = nn.Sequential(
            nn.Conv2d(in_channels, features, 3, padding=1),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True))
        self.down2 = nn.Sequential(
            nn.Conv2d(features, features*2, 3, padding=1),
            nn.BatchNorm2d(features*2),
            nn.ReLU(inplace=True))
        self.down3 = nn.Sequential(
            nn.Conv2d(features*2, features*4, 3, padding=1),
            nn.BatchNorm2d(features*4),
            nn.ReLU(inplace=True))
        self.down4 = nn.Sequential(
            nn.Conv2d(features*4, features*8, 3, padding=1),
            nn.BatchNorm2d(features*8),
            nn.ReLU(inplace=True))
        
        # 注意力模块
        self.attention1 = SelfAttention(features*2)
        self.attention2 = SelfAttention(features*4)
        self.attention3 = SelfAttention(features*8)
        
        # 眼部特定注意力
        self.eye_attention1 = EyeAttention(features*2)
        self.eye_attention2 = EyeAttention(features*4)
        self.eye_attention3 = EyeAttention(features*8)
        
        # 结构保持模块
        self.structure_preserve1 = StructurePreserveBlock(features*2)
        self.structure_preserve2 = StructurePreserveBlock(features*4)
        self.structure_preserve3 = StructurePreserveBlock(features*8)
        
        # 瓶颈层
        self.bottleneck = nn.Sequential(
            nn.Conv2d(features*8, features*8, 3, padding=1),
            nn.BatchNorm2d(features*8),
            nn.ReLU(inplace=True))
        
        # 解码器 - 修改上采样层的输出通道数和上采样方式
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(features*8, features*8, 4, stride=2, padding=1),
            nn.BatchNorm2d(features*8),
            nn.ReLU(inplace=True))
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(features*8, features*4, 4, stride=2, padding=1),
            nn.BatchNorm2d(features*4),
            nn.ReLU(inplace=True))
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(features*4, features*2, 4, stride=2, padding=1),
            nn.BatchNorm2d(features*2),
            nn.ReLU(inplace=True))
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(features*2, features, 4, stride=2, padding=1),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, 3, 3, padding=1),
            nn.Tanh())
        
        # 残差连接
        self.residual1 = ResidualBlock(features*2)
        self.residual2 = ResidualBlock(features*4)
        self.residual3 = ResidualBlock(features*8)
        
        # 添加通道调整层 - 修正通道数
        self.channel_adjust1 = nn.Conv2d(features*8 + features*8, features*8, 1)
        self.channel_adjust2 = nn.Conv2d(features*4 + features*4, features*4, 1)
        self.channel_adjust3 = nn.Conv2d(features*2 + features*2, features*2, 1)

    def forward(self, x):
        # 保存输入尺寸
        input_size = x.size()
        
        # 编码器路径
        if self.use_checkpointing and self.training:
            x1 = torch.utils.checkpoint.checkpoint(self.down1, x)
            x2 = torch.utils.checkpoint.checkpoint(self.down2, self.pool(x1))
            x2 = torch.utils.checkpoint.checkpoint(self.attention1, x2)
            x2 = torch.utils.checkpoint.checkpoint(self.eye_attention1, x2)
            x2 = torch.utils.checkpoint.checkpoint(self.structure_preserve1, x2)
            x2 = torch.utils.checkpoint.checkpoint(self.residual1, x2)
            
            x3 = torch.utils.checkpoint.checkpoint(self.down3, self.pool(x2))
            x3 = torch.utils.checkpoint.checkpoint(self.attention2, x3)
            x3 = torch.utils.checkpoint.checkpoint(self.eye_attention2, x3)
            x3 = torch.utils.checkpoint.checkpoint(self.structure_preserve2, x3)
            x3 = torch.utils.checkpoint.checkpoint(self.residual2, x3)
            
            x4 = torch.utils.checkpoint.checkpoint(self.down4, self.pool(x3))
            x4 = torch.utils.checkpoint.checkpoint(self.attention3, x4)
            x4 = torch.utils.checkpoint.checkpoint(self.eye_attention3, x4)
            x4 = torch.utils.checkpoint.checkpoint(self.structure_preserve3, x4)
            x4 = torch.utils.checkpoint.checkpoint(self.residual3, x4)
            
            # 瓶颈层
            x = torch.utils.checkpoint.checkpoint(self.bottleneck, self.pool(x4))
        else:
            x1 = self.down1(x)
            x2 = self.down2(self.pool(x1))
            x2 = self.attention1(x2)
            x2 = self.eye_attention1(x2)
            x2 = self.structure_preserve1(x2)
            x2 = self.residual1(x2)
            
            x3 = self.down3(self.pool(x2))
            x3 = self.attention2(x3)
            x3 = self.eye_attention2(x3)
            x3 = self.structure_preserve2(x3)
            x3 = self.residual2(x3)
            
            x4 = self.down4(self.pool(x3))
            x4 = self.attention3(x4)
            x4 = self.eye_attention3(x4)
            x4 = self.structure_preserve3(x4)
            x4 = self.residual3(x4)
            
            # 瓶颈层
            x = self.bottleneck(self.pool(x4))
        
        # 解码器路径 (带跳跃连接)
        if self.use_checkpointing and self.training:
            x = torch.utils.checkpoint.checkpoint(self.up1, x)
            x = torch.cat([x, x4], dim=1)
            x = self.channel_adjust1(x)
            x = torch.utils.checkpoint.checkpoint(self.residual3, x)
            
            x = torch.utils.checkpoint.checkpoint(self.up2, x)
            x = torch.cat([x, x3], dim=1)
            x = self.channel_adjust2(x)
            x = torch.utils.checkpoint.checkpoint(self.residual2, x)
            
            x = torch.utils.checkpoint.checkpoint(self.up3, x)
            x = torch.cat([x, x2], dim=1)
            x = self.channel_adjust3(x)
            x = torch.utils.checkpoint.checkpoint(self.residual1, x)
            
            x = torch.utils.checkpoint.checkpoint(self.up4, x)
        else:
            x = self.up1(x)
            x = torch.cat([x, x4], dim=1)
            x = self.channel_adjust1(x)
            x = self.residual3(x)
            
            x = self.up2(x)
            x = torch.cat([x, x3], dim=1)
            x = self.channel_adjust2(x)
            x = self.residual2(x)
            
            x = self.up3(x)
            x = torch.cat([x, x2], dim=1)
            x = self.channel_adjust3(x)
            x = self.residual1(x)
            
            x = self.up4(x)
        
        # 确保输出尺寸与输入相同
        if x.size() != input_size:
            x = F.interpolate(x, size=input_size[2:], mode='bilinear', align_corners=False)
        
        return x

    def pool(self, x):
        return F.max_pool2d(x, 2)

class SpectralNormDiscriminator(nn.Module):
    """使用谱归一化的判别器"""
    def __init__(self, in_channels=3, features=64):
        super().__init__()
        
        def spectral_norm(module):
            return nn.utils.spectral_norm(module)
        
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels*2, features, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(features, features*2, 4, stride=2, padding=1)),
            nn.BatchNorm2d(features*2),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(features*2, features*4, 4, stride=2, padding=1)),
            nn.BatchNorm2d(features*4),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(features*4, 1, 4, stride=1, padding=1)),
            nn.Sigmoid())

    def forward(self, x, y):
        x = torch.cat([x, y], dim=1)
        return self.net(x)

class ImprovedPPOPolicy(nn.Module):
    """改进的PPO策略网络"""
    def __init__(self, state_dim=512, action_dim=512, hidden_dim=256):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh())
        
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1))
        
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.old_log_probs = []
        
    def forward(self, x):
        return self.actor(x), self.critic(x)
    
    def select_action(self, state):
        state = torch.FloatTensor(state)
        mean, _ = self.forward(state)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        self.old_log_probs.append(dist.log_prob(action).detach())
        return action.numpy()
    
    def evaluate_actions(self, state, action):
        mean, value = self.forward(state)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(action)
        entropy = dist.entropy().mean()
        return log_prob, value, entropy 

class MedicalAttentionGAN(nn.Module):
    def __init__(self, in_channels=3, features=64):
        super().__init__()
        self.use_checkpointing = False
        
        # 预训练的眼部分割模型
        self.seg_net = models.segmentation.fcn_resnet50(pretrained=True)
        self.seg_net.eval()
        for param in self.seg_net.parameters():
            param.requires_grad = False
            
        # 多尺度解剖约束模块
        self.structure_loss = MultiScaleStructureLoss(
            scales=[64, 128, 256],
            weights=[0.5, 0.3, 0.2]
        )
        
        # 血管连续性注意力 - 修改初始化参数
        self.vessel_attn = VesselConnectivityAttention(
            in_channels=3,  # 修改为3通道输入
            direction_bins=8
        )
        
        # 编码器
        self.down1 = nn.Sequential(
            nn.Conv2d(in_channels, features, 3, padding=1),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True))
        self.down2 = nn.Sequential(
            nn.Conv2d(features, features*2, 3, padding=1),
            nn.BatchNorm2d(features*2),
            nn.ReLU(inplace=True))
        self.down3 = nn.Sequential(
            nn.Conv2d(features*2, features*4, 3, padding=1),
            nn.BatchNorm2d(features*4),
            nn.ReLU(inplace=True))
        self.down4 = nn.Sequential(
            nn.Conv2d(features*4, features*8, 3, padding=1),
            nn.BatchNorm2d(features*8),
            nn.ReLU(inplace=True))
        
        # 注意力模块
        self.attention1 = SelfAttention(features*2)
        self.attention2 = SelfAttention(features*4)
        self.attention3 = SelfAttention(features*8)
        
        # 血管方向注意力
        self.vessel_dir_attn1 = VesselDirectionAttention(features*2)
        self.vessel_dir_attn2 = VesselDirectionAttention(features*4)
        self.vessel_dir_attn3 = VesselDirectionAttention(features*8)
        
        # 瓶颈层
        self.bottleneck = nn.Sequential(
            nn.Conv2d(features*8, features*8, 3, padding=1),
            nn.BatchNorm2d(features*8),
            nn.ReLU(inplace=True))
        
        # 解码器
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(features*8, features*8, 4, stride=2, padding=1),
            nn.BatchNorm2d(features*8),
            nn.ReLU(inplace=True))
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(features*8, features*4, 4, stride=2, padding=1),
            nn.BatchNorm2d(features*4),
            nn.ReLU(inplace=True))
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(features*4, features*2, 4, stride=2, padding=1),
            nn.BatchNorm2d(features*2),
            nn.ReLU(inplace=True))
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(features*2, features, 4, stride=2, padding=1),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, 3, 3, padding=1),
            nn.Tanh())
        
        # CDR估计模块
        self.cdr_estimator = DifferentiableCDREstimator()
        
        # 通道调整层
        self.channel_adjust1 = nn.Conv2d(features*8 + features*8, features*8, 1)
        self.channel_adjust2 = nn.Conv2d(features*4 + features*4, features*4, 1)
        self.channel_adjust3 = nn.Conv2d(features*2 + features*2, features*2, 1)
        
    def forward(self, x):
        # 保存输入尺寸
        input_size = x.size()
        
        # 编码器路径
        x1 = self.down1(x)
        x2 = self.down2(self.pool(x1))
        x2 = self.attention1(x2)
        x2 = self.vessel_dir_attn1(x2)
        
        x3 = self.down3(self.pool(x2))
        x3 = self.attention2(x3)
        x3 = self.vessel_dir_attn2(x3)
        
        x4 = self.down4(self.pool(x3))
        x4 = self.attention3(x4)
        x4 = self.vessel_dir_attn3(x4)
        
        # 瓶颈层
        x = self.bottleneck(self.pool(x4))
        
        # 解码器路径
        x = self.up1(x)
        x = torch.cat([x, x4], dim=1)
        x = self.channel_adjust1(x)
        
        x = self.up2(x)
        x = torch.cat([x, x3], dim=1)
        x = self.channel_adjust2(x)
        
        x = self.up3(x)
        x = torch.cat([x, x2], dim=1)
        x = self.channel_adjust3(x)
        
        x = self.up4(x)
        
        # 确保输出尺寸与输入相同
        if x.size() != input_size:
            x = F.interpolate(x, size=input_size[2:], mode='bilinear', align_corners=False)
        
        return x
    
    def pool(self, x):
        return F.max_pool2d(x, 2)

class VesselDirectionAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # 8方向卷积核检测血管走向
        self.direction_convs = nn.ModuleList([
            nn.Conv2d(channels, channels, 3, padding=1) for _ in range(8)
        ])
        
    def forward(self, x):
        responses = [conv(x) for conv in self.direction_convs]
        return torch.stack(responses).max(dim=0)[0]

class DifferentiableCDREstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.cup_detector = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        self.disc_detector = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        cup_mask = self.cup_detector(x)
        disc_mask = self.disc_detector(x)
        cdr = cup_mask.sum() / (disc_mask.sum() + 1e-6)
        return cdr

class MultiScaleStructureLoss(nn.Module):
    def __init__(self, scales=[64, 128, 256], weights=[0.5, 0.3, 0.2]):
        super().__init__()
        self.scales = scales
        self.weights = weights
        
    def forward(self, fake, target):
        total_loss = 0
        for scale, weight in zip(self.scales, self.weights):
            if fake.size(2) > scale:
                fake_scaled = F.interpolate(fake, size=(scale, scale), mode='bilinear', align_corners=False)
                target_scaled = F.interpolate(target, size=(scale, scale), mode='bilinear', align_corners=False)
                loss = F.mse_loss(fake_scaled, target_scaled)
                total_loss += weight * loss
        return total_loss

class VesselConnectivityAttention(nn.Module):
    def __init__(self, in_channels=3, direction_bins=8):
        super().__init__()
        self.direction_bins = direction_bins
        # 首先将3通道输入转换为64通道特征
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        # 然后进行方向检测
        self.conv = nn.Conv2d(64, direction_bins, 3, padding=1)
        self.attention = nn.Sequential(
            nn.Conv2d(direction_bins, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # 提取特征
        features = self.feature_extractor(x)
        # 检测血管方向
        directions = self.conv(features)
        # 生成注意力图
        attn = self.attention(directions)
        return x * attn
    
    def calculate_continuity_loss(self, fake, target):
        # 提取特征
        fake_features = self.feature_extractor(fake)
        target_features = self.feature_extractor(target)
        # 计算方向
        fake_directions = self.conv(fake_features)
        target_directions = self.conv(target_features)
        return F.mse_loss(fake_directions, target_directions) 