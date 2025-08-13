import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np
from scipy.special import j1

class PhysicalDeblurModule(nn.Module):
    """物理模型约束模块"""
    def __init__(self):
        super().__init__()
        # 光学系统参数
        self.psf_size = 5  # 点扩散函数大小
        self.wavelength = 0.55e-6  # 光波长(m)
        self.pixel_size = 5e-6  # 像素大小(m)
        self.f_number = 2.8  # F数
        
        # 初始化PSF
        self.register_buffer('psf', self._create_psf())
        
    def _create_psf(self):
        """创建点扩散函数"""
        x = torch.linspace(-self.psf_size//2, self.psf_size//2, self.psf_size)
        y = torch.linspace(-self.psf_size//2, self.psf_size//2, self.psf_size)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        
        # 计算Airy斑
        r = torch.sqrt(X**2 + Y**2)
        k = 2 * np.pi / self.wavelength
        z = k * self.f_number * self.pixel_size * r
        
        # 使用scipy的j1函数
        z_np = z.cpu().numpy()
        j1_z = torch.from_numpy(j1(z_np)).to(z.device)
        psf = (2 * j1_z / z)**2
        psf = psf / psf.sum()
        
        return psf.unsqueeze(0).unsqueeze(0)
    
    def forward(self, x):
        """应用物理模型约束"""
        # 对每个通道分别应用PSF
        psf = self.psf.expand(x.size(1), -1, -1, -1)
        blurred = F.conv2d(x, psf, padding=self.psf_size//2, groups=x.size(1))
        return blurred

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 修改通道注意力模块的结构以匹配输入通道数
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1),  # 使用输入通道数
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1)  # 输出通道数匹配输入
        )
        
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return torch.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2)
        
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return torch.sigmoid(x)

class Generator(nn.Module):
    """生成器网络"""
    def __init__(self, features=128):
        super(Generator, self).__init__()
        
        # 初始卷积层
        self.init_conv = nn.Sequential(
            nn.Conv2d(3, features, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True)
        )
        
        # 注意力模块 - 为每个下采样层创建对应的注意力模块
        self.channel_attention1 = ChannelAttention(features)
        self.channel_attention2 = ChannelAttention(features*2)
        self.channel_attention3 = ChannelAttention(features*4)
        self.channel_attention4 = ChannelAttention(features*8)
        self.spatial_attention = SpatialAttention()
        
        # 物理约束模块
        self.physical_constraint = PhysicalDeblurModule()
        
        # 下采样路径
        self.down1 = nn.Sequential(
            nn.Conv2d(features, features*2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(features*2),
            nn.ReLU(inplace=True)
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(features*2, features*4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(features*4),
            nn.ReLU(inplace=True)
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(features*4, features*8, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(features*8),
            nn.ReLU(inplace=True)
        )
        
        # 残差块
        self.res_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(features*8, features*8, kernel_size=3, padding=1),
                nn.BatchNorm2d(features*8),
                nn.ReLU(inplace=True),
                nn.Conv2d(features*8, features*8, kernel_size=3, padding=1),
                nn.BatchNorm2d(features*8)
            ) for _ in range(7)
        ])
        
        # 上采样路径
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(features*8, features*4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(features*4),
            nn.ReLU(inplace=True)
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(features*4, features*2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(features*2),
            nn.ReLU(inplace=True)
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(features*2, features, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True)
        )
        
        # 输出层
        self.output = nn.Sequential(
            nn.Conv2d(features, features//2, kernel_size=3, padding=1),
            nn.BatchNorm2d(features//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(features//2, 3, kernel_size=3, padding=1),
            nn.Tanh()
        )
        
    def forward(self, x):
        # 初始特征提取
        x = self.init_conv(x)
        
        # 注意力机制 - 应用对应的注意力模块
        x = x * self.channel_attention1(x) * self.spatial_attention(x)
        
        # 物理约束
        x = self.physical_constraint(x)
        
        # 下采样
        d1 = self.down1(x)
        d1 = d1 * self.channel_attention2(d1)
        
        d2 = self.down2(d1)
        d2 = d2 * self.channel_attention3(d2)
        
        d3 = self.down3(d2)
        d3 = d3 * self.channel_attention4(d3)
        
        # 残差块处理
        res = d3
        for block in self.res_blocks:
            residual = res
            res = block(res)
            res = F.relu(res + residual)
        
        # 上采样
        u1 = self.up1(res)
        u2 = self.up2(u1)
        u3 = self.up3(u2)
        
        # 输出
        out = self.output(u3)
        
        return out

class Discriminator(nn.Module):
    """判别器网络 (PatchGAN)"""
    def __init__(self, in_channels=3, features=64):  # Changed default features to 64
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
            
            nn.Conv2d(features*8, 1, 4, stride=1, padding=1)
        )
        
    def forward(self, x, y):
        # 确保输入尺寸匹配
        if x.size() != y.size():
            y = F.interpolate(y, size=x.size()[2:], mode='bilinear', align_corners=False)
        return self.net(torch.cat([x, y], dim=1))

class MedicalGAN(nn.Module):
    """医学图像去模糊GAN"""
    def __init__(self, in_channels=3, features=128):  # Keep generator features at 128
        super().__init__()
        self.generator = Generator(features)  # Generator uses 128 features
        self.discriminator = Discriminator(in_channels, features=64)  # Discriminator uses 64 features
        
        # 预训练的眼部分割模型
        self.seg_net = models.segmentation.fcn_resnet50(pretrained=True)
        self.seg_net.eval()
        for param in self.seg_net.parameters():
            param.requires_grad = False
            
        # 加载本地预训练的VGG16权重
        vgg = models.vgg16()
        vgg_weights = torch.load(r"C:\Users\91144\Desktop\qinguangyan\vgg16-397923af.pth")
        vgg.load_state_dict(vgg_weights)
        self.vgg = vgg.features[:16].eval()
        for param in self.vgg.parameters():
            param.requires_grad = False
        
    def forward(self, x):
        # 生成去模糊图像
        deblurred = self.generator(x)
        
        # 获取分割结果
        with torch.no_grad():
            seg_map = self.seg_net(deblurred)['out']
        
        return {
            'deblurred': deblurred,
            'seg_map': seg_map
        } 