import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg16

class PSFEstimationNet(nn.Module):
    """PSF估计子网络"""
    def __init__(self):
        super(PSFEstimationNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 32, 3, padding=1)
        self.conv4 = nn.Conv2d(32, 1, 3, padding=1)
        
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        psf = self.conv4(x)
        # 添加数值稳定性
        psf = F.softmax(psf.view(psf.size(0), -1), dim=1).view_as(psf)
        return psf

class ResidualBlock(nn.Module):
    """残差块"""
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        
    def forward(self, x):
        residual = x
        x = F.relu(self.conv1(x))
        x = self.conv2(x)
        x += residual
        return F.relu(x)

class OCTGenerator(nn.Module):
    """OCT图像生成器"""
    def __init__(self, features=64):
        super(OCTGenerator, self).__init__()
        self.psf_net = PSFEstimationNet()
        
        # 编码器
        self.enc1 = nn.Conv2d(3, features, 3, padding=1)
        self.enc2 = nn.Conv2d(features, features*2, 3, padding=1)
        self.enc3 = nn.Conv2d(features*2, features*4, 3, padding=1)
        
        # 残差块
        self.res_blocks = nn.Sequential(
            ResidualBlock(features*4),
            ResidualBlock(features*4),
            ResidualBlock(features*4)
        )
        
        # 解码器
        self.dec3 = nn.Conv2d(features*4, features*2, 3, padding=1)
        self.dec2 = nn.Conv2d(features*2, features, 3, padding=1)
        self.dec1 = nn.Conv2d(features, 3, 3, padding=1)
        
    def forward(self, x):
        # PSF估计
        psf = self.psf_net(x)
        
        # 编码
        x1 = F.relu(self.enc1(x))
        x2 = F.relu(self.enc2(x1))
        x3 = F.relu(self.enc3(x2))
        
        # 残差块
        x = self.res_blocks(x3)
        
        # 解码
        x = F.relu(self.dec3(x))
        x = F.relu(self.dec2(x))
        x = self.dec1(x)
        
        return {'deblurred': x, 'psf': psf}

class MultiScaleDiscriminator(nn.Module):
    """多尺度判别器"""
    def __init__(self, features=64):
        super(MultiScaleDiscriminator, self).__init__()
        
        # 全局分支
        self.global_net = nn.Sequential(
            nn.Conv2d(6, features, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(features),
            nn.Conv2d(features, features*2, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(features*2),
            nn.Conv2d(features*2, features*4, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(features*4),
            nn.Conv2d(features*4, 1, 4, stride=1, padding=1)
        )
        
        # 局部分支 (PatchGAN)
        self.local_net = nn.Sequential(
            nn.Conv2d(6, features, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(features),
            nn.Conv2d(features, features*2, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(features*2),
            nn.Conv2d(features*2, features*4, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(features*4),
            nn.Conv2d(features*4, 1, 4, stride=1, padding=1)
        )
        
    def forward(self, x, y):
        # 连接输入和目标
        xy = torch.cat([x, y], dim=1)
        
        # 全局和局部判别
        global_out = self.global_net(xy)
        local_out = self.local_net(xy)
        
        # 添加数值稳定性
        global_out = torch.tanh(global_out)
        local_out = torch.tanh(local_out)
        
        return global_out, local_out

class OCTEnhancedGAN(nn.Module):
    """OCT增强GAN模型"""
    def __init__(self, features=64):
        super(OCTEnhancedGAN, self).__init__()
        self.generator = OCTGenerator(features)
        self.discriminator = MultiScaleDiscriminator(features)
        
        # 加载预训练的VGG16用于感知损失
        vgg = vgg16(pretrained=True)
        self.vgg_features = nn.Sequential(*list(vgg.features)[:16]).eval()
        for param in self.vgg_features.parameters():
            param.requires_grad = False
            
    def forward(self, x):
        return self.generator(x) 