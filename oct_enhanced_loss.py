import torch
import torch.nn as nn
import torch.nn.functional as F

class OCTEnhancedLoss(nn.Module):
    def __init__(self, cdr_weight=0.5, edge_weight=0.3, layer_weight=0.2):
        super(OCTEnhancedLoss, self).__init__()
        self.cdr_weight = cdr_weight
        self.edge_weight = edge_weight
        self.layer_weight = layer_weight
        
        # 边缘检测核
        self.sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).float().view(1, 1, 3, 3)
        self.sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).float().view(1, 1, 3, 3)
        
    def forward(self, deblurred, target, real_pred=None, fake_pred=None, psf=None):
        loss_dict = {}
        
        # 1. 对抗损失
        if real_pred is not None and fake_pred is not None:
            # 判别器损失
            real_global, real_local = real_pred
            fake_global, fake_local = fake_pred
            
            # 添加标签平滑化
            real_label = 0.9  # 不是1.0，而是0.9
            fake_label = 0.1  # 不是0.0，而是0.1
            
            # 使用BCEWithLogitsLoss，它包含了数值稳定的sigmoid
            d_loss_real_global = F.binary_cross_entropy_with_logits(
                real_global, 
                torch.full_like(real_global, real_label, device=real_global.device)
            )
            d_loss_fake_global = F.binary_cross_entropy_with_logits(
                fake_global, 
                torch.full_like(fake_global, fake_label, device=fake_global.device)
            )
            d_loss_real_local = F.binary_cross_entropy_with_logits(
                real_local, 
                torch.full_like(real_local, real_label, device=real_local.device)
            )
            d_loss_fake_local = F.binary_cross_entropy_with_logits(
                fake_local, 
                torch.full_like(fake_local, fake_label, device=fake_local.device)
            )
            
            # 检查损失值是否为NaN
            if torch.isnan(d_loss_real_global) or torch.isnan(d_loss_fake_global) or \
               torch.isnan(d_loss_real_local) or torch.isnan(d_loss_fake_local):
                print("警告: 判别器损失计算出现NaN")
                return {'d_loss': torch.tensor(0.0, device=deblurred.device, requires_grad=True)}
            
            loss_dict['d_loss'] = d_loss_real_global + d_loss_fake_global + d_loss_real_local + d_loss_fake_local
            
            # 生成器损失
            g_loss_global = F.binary_cross_entropy_with_logits(
                fake_global, 
                torch.ones_like(fake_global, device=fake_global.device)
            )
            g_loss_local = F.binary_cross_entropy_with_logits(
                fake_local, 
                torch.ones_like(fake_local, device=fake_local.device)
            )
            loss_dict['g_loss'] = g_loss_global + g_loss_local
        
        # 2. 重建损失
        l1_loss = F.l1_loss(deblurred, target)
        loss_dict['l1_loss'] = l1_loss
        
        # 3. 边缘保持损失
        if self.edge_weight > 0:
            edge_loss = self._compute_edge_loss(deblurred, target)
            loss_dict['edge_loss'] = edge_loss * self.edge_weight
        
        # 4. PSF物理一致性损失
        if psf is not None:
            psf_loss = self._compute_psf_loss(deblurred, target, psf)
            loss_dict['psf_loss'] = psf_loss
        
        # 5. CDR相关损失
        if self.cdr_weight > 0:
            cdr_loss = self._compute_cdr_loss(deblurred, target)
            loss_dict['cdr_loss'] = cdr_loss * self.cdr_weight
        
        # 计算总损失
        total_loss = sum(loss_dict.values())
        loss_dict['total_loss'] = total_loss
        
        return loss_dict
    
    def _compute_edge_loss(self, pred, target):
        """计算边缘保持损失"""
        # 将Sobel算子移到正确的设备上
        device = pred.device
        sobel_x = self.sobel_x.to(device)
        sobel_y = self.sobel_y.to(device)
        
        # 对每个通道计算边缘
        pred_edges = []
        target_edges = []
        
        for c in range(pred.size(1)):
            pred_c = pred[:, c:c+1]
            target_c = target[:, c:c+1]
            
            pred_edges_x = F.conv2d(pred_c, sobel_x, padding=1)
            pred_edges_y = F.conv2d(pred_c, sobel_y, padding=1)
            # 添加数值稳定性
            pred_edges.append(torch.sqrt(pred_edges_x**2 + pred_edges_y**2 + 1e-6))
            
            target_edges_x = F.conv2d(target_c, sobel_x, padding=1)
            target_edges_y = F.conv2d(target_c, sobel_y, padding=1)
            # 添加数值稳定性
            target_edges.append(torch.sqrt(target_edges_x**2 + target_edges_y**2 + 1e-6))
        
        pred_edges = torch.cat(pred_edges, dim=1)
        target_edges = torch.cat(target_edges, dim=1)
        
        return F.l1_loss(pred_edges, target_edges)
    
    def _compute_psf_loss(self, deblurred, target, psf):
        """计算PSF物理一致性损失"""
        # 对每个通道分别应用PSF
        blurred = []
        for c in range(deblurred.size(1)):
            # 计算正确的padding大小以保持输出尺寸
            pad_size = (psf.size(-1) - 1) // 2
            # 添加数值稳定性
            deblurred_c = torch.clamp(deblurred[:, c:c+1], -1, 1)
            blurred_c = F.conv2d(deblurred_c, psf, padding=pad_size)
            blurred.append(blurred_c)
        
        # 将PSF输出转换为与目标相同的通道数
        blurred = torch.cat(blurred, dim=1)  # [B, C, H, W]
        blurred = blurred.mean(dim=1, keepdim=True)  # [B, 1, H, W]
        blurred = blurred.repeat(1, target.size(1), 1, 1)  # [B, C, H, W]
        
        # 确保输出尺寸与目标尺寸匹配
        if blurred.size() != target.size():
            blurred = F.interpolate(blurred, size=target.size()[2:], mode='bilinear', align_corners=False)
        
        # 添加数值稳定性
        blurred = torch.clamp(blurred, -1, 1)
        target = torch.clamp(target, -1, 1)
            
        return F.l1_loss(blurred, target)
    
    def _compute_cdr_loss(self, pred, target):
        """计算CDR相关损失"""
        # 对每个通道分别计算CDR
        pred_cdr = torch.mean(pred, dim=[2, 3])
        target_cdr = torch.mean(target, dim=[2, 3])
        # 添加数值稳定性
        pred_cdr = torch.clamp(pred_cdr, -1, 1)
        target_cdr = torch.clamp(target_cdr, -1, 1)
        return F.l1_loss(pred_cdr, target_cdr) 