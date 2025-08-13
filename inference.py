import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
import argparse
from medical_deblur_net import MedicalDeblurNet
from train import EyeDeblurDataset

def load_model(model_path, device):
    """加载模型"""
    model = MedicalDeblurNet().to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

def preprocess_image(image_path, img_size=256):
    """预处理图像"""
    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image = transform(image)
    return image.unsqueeze(0)

def postprocess_image(tensor):
    """后处理图像"""
    # 反归一化
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    tensor = tensor * std + mean
    
    # 裁剪到[0,1]范围
    tensor = torch.clamp(tensor, 0, 1)
    
    # 转换为PIL图像
    tensor = tensor.squeeze(0).cpu()
    image = T.ToPILImage()(tensor)
    return image

def inference_single_image(model, image_path, output_path, device, img_size=256):
    """对单张图像进行推理"""
    # 预处理
    image = preprocess_image(image_path, img_size).to(device)
    
    # 推理
    with torch.no_grad():
        output = model(image)
    
    # 后处理
    result = postprocess_image(output['output'])
    
    # 保存结果
    result.save(output_path)
    print(f"结果已保存到: {output_path}")

def inference_dataset(model, data_path, output_dir, device, img_size=256, batch_size=4):
    """对数据集进行推理"""
    # 创建数据集
    dataset = EyeDeblurDataset(
        data_path,
        split='test',
        img_size=img_size,
        is_train=False
    )
    
    # 创建数据加载器
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 推理
    for batch in tqdm(dataloader, desc="推理中"):
        # 获取数据
        images = batch['image'].to(device)
        image_paths = batch['image_path']
        
        # 推理
        with torch.no_grad():
            outputs = model(images)
        
        # 保存结果
        for i, (output, image_path) in enumerate(zip(outputs['output'], image_paths)):
            # 获取文件名
            filename = Path(image_path).name
            output_path = output_dir / filename
            
            # 后处理并保存
            result = postprocess_image(output.unsqueeze(0))
            result.save(output_path)

def main():
    parser = argparse.ArgumentParser(description='医学图像去模糊推理')
    parser.add_argument('--model_path', type=str, required=True,
                      help='模型路径')
    parser.add_argument('--input_path', type=str, required=True,
                      help='输入图像或数据集路径')
    parser.add_argument('--output_path', type=str, required=True,
                      help='输出路径')
    parser.add_argument('--img_size', type=int, default=256,
                      help='图像大小')
    parser.add_argument('--batch_size', type=int, default=4,
                      help='批次大小')
    parser.add_argument('--use_gpu', action='store_true',
                      help='是否使用GPU')
    parser.add_argument('--gpu_id', type=int, default=0,
                      help='GPU ID')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device(f"cuda:{args.gpu_id}" if args.use_gpu and torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 加载模型
    model = load_model(args.model_path, device)
    
    # 判断输入是单张图像还是数据集
    input_path = Path(args.input_path)
    if input_path.is_file():
        # 单张图像推理
        inference_single_image(
            model,
            args.input_path,
            args.output_path,
            device,
            args.img_size
        )
    else:
        # 数据集推理
        inference_dataset(
            model,
            args.input_path,
            args.output_path,
            device,
            args.img_size,
            args.batch_size
        )

if __name__ == "__main__":
    main() 