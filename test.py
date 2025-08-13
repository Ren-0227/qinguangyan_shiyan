import torch
import torch.nn as nn
import os
from pathlib import Path
import json
import argparse
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import torchvision
from PIL import Image
import cv2
import torch.nn.functional as F
from torch.utils.data import DataLoader  # 导入 DataLoader
from torchvision import transforms

# 导入训练代码中的数据集类
from train import EyeDeblurDataset
from medical_deblur_net import MedicalDeblurNet
from medical_deblur_loss import MedicalDeblurLoss
from medical_gan_deblur import MedicalGAN
from medical_gan_loss import MedicalGANLoss

def calculate_psnr(pred, target):
    """计算 PSNR """
    mse = F.mse_loss(pred, target)
    return (10 * torch.log10(1.0 / mse)).item()

def calculate_ssim(pred, target):
    """计算 SSIM """
    # 确保输入在 [0, 1] 范围内
    pred = torch.clamp(pred, 0, 1)
    target = torch.clamp(target, 0, 1)
    
    C1 = (0.01 * 1.0) ** 2
    C2 = (0.03 * 1.0) ** 2

    pred = pred.unsqueeze(0) if pred.dim() == 3 else pred
    target = target.unsqueeze(0) if target.dim() == 3 else target

    mu_x = torch.nn.functional.avg_pool2d(pred, 3, 1, 1)
    mu_y = torch.nn.functional.avg_pool2d(target, 3, 1, 1)

    sigma_x = torch.nn.functional.avg_pool2d(pred ** 2, 3, 1, 1) - mu_x ** 2
    sigma_y = torch.nn.functional.avg_pool2d(target ** 2, 3, 1, 1) - mu_y ** 2
    sigma_xy = torch.nn.functional.avg_pool2d(pred * target, 3, 1, 1) - mu_x * mu_y

    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2))
    return ssim_map.mean().item()

def calculate_cdr_error(pred, target, cdr_gt):
    """计算 CDR 误差"""
    # 这里需要实现具体的 CDR 估计逻辑
    # 暂时使用简单的像素均值作为估计
    pred_cdr = torch.mean(pred, dim=[1, 2, 3])  # 假设 pred 是 (B, C, H, W)
    target_cdr = torch.mean(target, dim=[1, 2, 3])  # 假设 target 是 (B, C, H, W)
    return torch.abs(pred_cdr - target_cdr).mean().item()

def test_model(args):
    # 设置设备
    device = torch.device(f"cuda:{args.gpu_id}" if args.use_gpu and torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 创建保存目录
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载模型
    if args.model_type == 'deblur':
        model = MedicalDeblurNet().to(device)
        criterion = MedicalDeblurLoss().to(device)
        checkpoint = torch.load(args.model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    elif args.model_type == 'gan':
        model = MedicalGAN(features=128).to(device)
        criterion = MedicalGANLoss().to(device)
        checkpoint = torch.load(args.model_path, map_location=device)
        
        # 加载生成器权重
        model.generator.load_state_dict(checkpoint['generator_state_dict'], strict=False)
        
        # 加载判别器权重
        model.discriminator.load_state_dict(checkpoint['discriminator_state_dict'], strict=False)
    
    # 创建数据集
    test_dataset = EyeDeblurDataset(
        args.data_path,
        split='test',
        img_size=args.img_size,
        is_train=False
    )
    
    # 创建数据加载器
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,  # 测试时通常使用 batch_size=1
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # 测试循环
    model.eval()
    metrics = defaultdict(list)
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            # 获取数据
            blurred = batch['image'].to(device)
            target = batch['image'].to(device)
            cdr_gt = batch['cdr'].to(device)
            
            # 前向传播
            if args.model_type == 'deblur':
                outputs = model(blurred)
                deblurred = outputs['output']
            elif args.model_type == 'gan':
                outputs = model(blurred)
                deblurred = outputs['deblurred']
            
            # 计算指标
            psnr = calculate_psnr(deblurred, target)
            ssim = calculate_ssim(deblurred, target)
            cdr_error = calculate_cdr_error(deblurred, target, cdr_gt)
            
            # 保存指标
            metrics['psnr'].append(psnr)
            metrics['ssim'].append(ssim)
            metrics['cdr_error'].append(cdr_error)
            
            # 保存结果图像
            if args.save_results:
                # 确保图像数据在 [0, 1] 范围内
                deblurred_np = deblurred.squeeze(0).cpu().numpy().transpose(1, 2, 0)
                deblurred_np = np.clip(deblurred_np, 0, 1)
                plt.imsave(save_dir / f"{batch['image_id'][0]}_deblurred.png", deblurred_np)
    
    # 计算平均指标
    avg_psnr = np.mean(metrics['psnr'])
    avg_ssim = np.mean(metrics['ssim'])
    avg_cdr_error = np.mean(metrics['cdr_error'])
    
    # 打印结果
    print(f"平均 PSNR: {avg_psnr:.2f} dB")
    print(f"平均 SSIM: {avg_ssim:.4f}")
    print(f"平均 CDR 误差: {avg_cdr_error:.4f}")
    
    # 保存结果
    results = {
        'avg_psnr': avg_psnr,
        'avg_ssim': avg_ssim,
        'avg_cdr_error': avg_cdr_error,
        'per_image_metrics': {
            'psnr': metrics['psnr'],
            'ssim': metrics['ssim'],
            'cdr_error': metrics['cdr_error']
        }
    }
    
    with open(save_dir / 'test_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    # 可视化指标
    plt.figure(figsize=(12, 8))
    
    plt.subplot(1, 3, 1)
    plt.plot(metrics['psnr'])
    plt.title(f"PSNR (Avg: {avg_psnr:.2f} dB)")
    plt.xlabel("Image Index")
    plt.ylabel("PSNR (dB)")
    
    plt.subplot(1, 3, 2)
    plt.plot(metrics['ssim'])
    plt.title(f"SSIM (Avg: {avg_ssim:.4f})")
    plt.xlabel("Image Index")
    plt.ylabel("SSIM")
    
    plt.subplot(1, 3, 3)
    plt.plot(metrics['cdr_error'])
    plt.title(f"CDR Error (Avg: {avg_cdr_error:.4f})")
    plt.xlabel("Image Index")
    plt.ylabel("CDR Error")
    
    plt.tight_layout()
    plt.savefig(save_dir / 'test_metrics.png')
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='测试医学图像去模糊模型')
    parser.add_argument('--data_path', type=str, 
                      default=r"C:\Users\91144\Desktop\qinguangyan\archive_2\ORIGA",
                      help='数据集路径')
    parser.add_argument('--save_dir', type=str, default='test_results', help='保存目录')
    parser.add_argument('--img_size', type=int, default=256, help='图像大小')
    parser.add_argument('--model_type', type=str, choices=['deblur', 'gan'], default='gan', help='模型类型')
    parser.add_argument('--model_path', type=str, 
                      default=r"C:\Users\91144\Desktop\qinguangyan\results\best_model.pth",
                      help='模型权重文件路径')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载器工作进程数')
    parser.add_argument('--use_gpu', action='store_true', default=True, help='是否使用 GPU')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU ID')
    parser.add_argument('--save_results', action='store_true', default=True, help='是否保存去模糊结果图像')

    args = parser.parse_args()
    test_model(args)