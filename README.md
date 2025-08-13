# 医学图像去模糊神经网络

这个项目实现了一系列深度学习网络，专门用于医学图像（特别是眼科OCT图像）的去模糊和增强处理。本项目融合了多种创新的网络结构和损失函数设计，以保持医学图像中关键的解剖结构和诊断特征。

## 项目特点

- **多种网络架构**：包含多种去模糊网络实现，如基础医学去模糊网络、GAN增强型去模糊网络和OCT专用增强网络
- **专业损失函数**：针对医学图像特点设计的损失函数，包括：
  - 解剖结构保持损失
  - 血管网络连续性损失
  - 青光眼特征保持损失
  - 图像质量损失
- **PSF估计**：点扩散函数估计子网络，更精确地估计模糊核
- **多尺度判别器**：全局和局部特征感知的判别网络
- **支持混合精度训练**：提高训练效率和速度
- **完整工作流程**：从数据预处理、模型训练到结果推理的完整流程

## 环境要求

- Python 3.7+
- PyTorch 1.7.0+
- torchvision 0.8.0+
- CUDA 10.2+ (用于GPU训练)
- 其他依赖见 requirements.txt

## 快速开始

### 安装

1. 克隆仓库：
```bash
git clone [repository_url]
cd [repository_name]
```

2. 安装依赖：
```bash
pip install -r requirements.txt
```

### 训练模型

基本训练命令：
```bash
python train.py \
    --data_path /path/to/dataset \
    --save_dir results \
    --img_size 256 \
    --batch_size 4 \
    --epochs 100 \
    --lr 1e-4 \
    --use_gpu \
    --gpu_id 0
```

使用改进模型训练：
```bash
python improved_trainer.py \
    --data_path /path/to/dataset \
    --save_dir results/improved \
    --model_type gan \
    --img_size 256 \
    --batch_size 4 \
    --epochs 200 \
    --lr 2e-4 \
    --use_gpu \
    --gpu_id 0 \
    --mixed_precision
```

### 推理

单张图像推理：
```bash
python inference.py \
    --model_path results/best_model.pth \
    --input_path /path/to/image.jpg \
    --output_path /path/to/output.jpg \
    --use_gpu \
    --gpu_id 0
```

数据集推理：
```bash
python inference.py \
    --model_path results/best_model.pth \
    --input_path /path/to/dataset \
    --output_path /path/to/output_dir \
    --batch_size 4 \
    --use_gpu \
    --gpu_id 0
```

## 项目结构

主要模块说明：

- `train.py`：基础训练脚本
- `train_copy.py`：备份训练脚本，包含实验性功能
- `improved_trainer.py`：改进的训练流程
- `improved_model.py`：改进的网络模型实现
- `inference.py`：模型推理脚本
- `medical_deblur_net.py`：基础医学图像去模糊网络
- `medical_deblur_loss.py`：基础医学图像去模糊损失函数
- `medical_gan_deblur.py`：GAN增强型医学图像去模糊网络
- `medical_gan_loss.py`：GAN增强型损失函数
- `oct_enhanced_gan.py`：OCT专用增强GAN网络
- `oct_enhanced_loss.py`：OCT专用增强损失函数
- `test.py`：模型测试和评估脚本

## 数据集格式

数据集应按照以下结构组织：
```
dataset/
├── train/
│   ├── images/  # 模糊图像
│   └── labels/  # 清晰图像（标签）
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

图像标签文件（可选）可包含以下信息：
- 图像路径
- 杯盘比(CDR)值
- 其他相关医学标注信息

## 网络架构

本项目实现了多种网络架构：

1. **基础医学去模糊网络**：U-Net风格的编码器-解码器结构
2. **GAN增强型去模糊网络**：生成对抗网络结构，包含生成器和判别器
3. **OCT增强GAN**：专为OCT图像设计的GAN网络，包含PSF估计子网络

特色组件：
- 多尺度特征提取
- 空间和通道注意力机制
- 残差连接
- 特征融合模块
- PSF估计子网络
- 多尺度判别器

## 评估指标

模型使用以下指标进行评估：
1. PSNR (Peak Signal-to-Noise Ratio)
2. SSIM (Structural Similarity Index)
3. MSE (Mean Squared Error)
4. CDR误差 (Cup-to-Disc Ratio Error，用于青光眼相关评估)
5. 诊断准确率提升

## 可视化

训练过程中的损失和指标可通过TensorBoard进行可视化：
```bash
tensorboard --logdir=results/logs
```

## 引用

如果您使用了本项目的代码，请引用：

```bibtex
@article{medical_deblur_2024,
  title={Medical Image Deblurring with Anatomical Structure Preservation},
  author={Your Name},
  journal={arXiv preprint},
  year={2024}
}
```
