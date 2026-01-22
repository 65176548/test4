# %%
# 黄斑中央凹检测 - UNet热图回归方法
import os
import numpy as np
import pandas as pd
import cv2
import random
from PIL import Image
import matplotlib.pyplot as plt
from glob import glob
import warnings
warnings.filterwarnings('ignore')

# PyTorch相关库
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import KFold
import torch.nn.functional as F

# 设置随机种子
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# 检查GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")
print("=" * 60)

# ========== 1. 设置路径和数据加载 ==========
DATA_DIR = '/kaggle/input/task44'
TRAIN_IMG_DIR = os.path.join(DATA_DIR, 'detection/train')
TEST_IMG_DIR = os.path.join(DATA_DIR, 'detection/test')
TRAIN_CSV = os.path.join(DATA_DIR, 'detection/fovea_localization_train_GT.csv')

# 加载训练标签
df_train = pd.read_csv(TRAIN_CSV)
print(f"训练数据: {len(df_train)} 张图像")
print(f"列名: {list(df_train.columns)}")

# 获取所有训练图像路径
train_images = sorted(glob(os.path.join(TRAIN_IMG_DIR, '*.jpg')))
print(f"\n找到 {len(train_images)} 张训练图像")

# 获取所有测试图像路径
test_images = sorted(glob(os.path.join(TEST_IMG_DIR, '*.jpg')))
print(f"找到 {len(test_images)} 张测试图像")

# 检查图像尺寸
sample_img = Image.open(train_images[0])
img_width, img_height = sample_img.size
print(f"\n图像尺寸示例: {img_width}×{img_height} 像素")
print("=" * 60)

# ========== 2. 创建UNet模型 (使用预训练ResNet34作为Encoder) ==========
class ConvBlock(nn.Module):
    """基本卷积块：Conv -> BN -> ReLU"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class DecoderBlock(nn.Module):
    """解码器块：上采样 + 拼接 + 卷积"""
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        # 确保尺寸匹配
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class ResNetUNet(nn.Module):
    """基于ResNet18/34预训练的UNet"""
    def __init__(self, n_classes=1, output_size=96, backbone='resnet34'):
        super().__init__()
        self.output_size = output_size
        
        # 加载预训练的ResNet
        if backbone == 'resnet18':
            resnet = models.resnet18(pretrained=True)
        else:
            resnet = models.resnet34(pretrained=True)
            
        # 编码器 (Encoder)
        self.enc0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu) # 64, H/2
        self.enc1 = resnet.layer1 # 64, H/4
        self.enc2 = resnet.layer2 # 128, H/8
        self.enc3 = resnet.layer3 # 256, H/16
        self.enc4 = resnet.layer4 # 512, H/32
        
        # 解码器 (Decoder)
        # ResNet18/34 layer channels: 64, 64, 128, 256, 512
        self.center = ConvBlock(512, 512)
        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 32)
        
        # 最终输出
        self.final = nn.Conv2d(32, n_classes, kernel_size=1)
        
    def forward(self, x):
        # Encoder
        x0 = self.enc0(x)      # 64, H/2
        x = F.max_pool2d(x0, 2)
        x1 = self.enc1(x)      # 64, H/4
        x2 = self.enc2(x1)     # 128, H/8
        x3 = self.enc3(x2)     # 256, H/16
        x4 = self.enc4(x3)     # 512, H/32
        
        # Center
        center = self.center(x4)
        
        # Decoder
        d4 = self.dec4(center, x3)
        d3 = self.dec3(d4, x2)
        d2 = self.dec2(d3, x1)
        d1 = self.dec1(d2, x0)
        
        # Final
        logits = self.final(d1)
        
        # 调整尺寸到 output_size
        if logits.shape[2] != self.output_size or logits.shape[3] != self.output_size:
            logits = F.interpolate(logits, size=(self.output_size, self.output_size), mode='bilinear', align_corners=False)
        
        return torch.sigmoid(logits)

# 兼容旧代码的别名，方便后面调用
UNet = ResNetUNet

# ========== 3. 创建热图Dataset类 ==========
class FoveaHeatmapDataset(Dataset):
    def __init__(self, image_paths, labels=None, is_train=True, img_size=384, heatmap_size=96, expand_factor=1):
        self.image_paths = image_paths
        self.labels = labels
        self.is_train = is_train
        self.img_size = img_size
        self.heatmap_size = heatmap_size
        self.expand_factor = expand_factor # 数据扩充倍数
        
        # 热图生成参数
        self.sigma = heatmap_size * 0.1  # 增大高斯核标准差 (0.05 -> 0.1)
        
        # 训练集：增强数据增强（包含几何变换）
        if self.is_train:
            self.transform = A.Compose([
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.7), # 增强几何变换概率和幅度
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.HueSaturationValue(p=0.3),
                A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.3), # 模拟遮挡/缺失
                A.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))
        else:
            # 验证/测试集：只进行resize和归一化
            self.transform = A.Compose([
                A.Resize(img_size, img_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))

    def _generate_heatmap(self, coords, height, width):
        """生成高斯热图"""
        heatmap = np.zeros((height, width), dtype=np.float32)
        # 确保坐标在范围内
        x, y = coords
        # 如果坐标无效或不可见，返回全零热图
        if x < 0 or y < 0 or x >= width or y >= height:
            return heatmap
        x = min(max(x, 0), width - 1)
        y = min(max(y, 0), height - 1)
        # 生成高斯热图
        xx, yy = np.meshgrid(np.arange(width), np.arange(height))
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        heatmap = np.exp(-d2 / (2 * self.sigma ** 2))
        return heatmap
    
    def __len__(self):
        if self.is_train:
            return len(self.image_paths) * self.expand_factor
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # 处理扩充索引
        if self.is_train:
            idx = idx % len(self.image_paths)
            
        # 加载图像
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 获取图像ID
        img_id = os.path.basename(img_path).split('.')[0]
        
        # 获取原始图像尺寸
        orig_img = Image.open(img_path)
        orig_width, orig_height = orig_img.size
        
        # 准备标签坐标
        keypoints = []
        has_label = False
        
        if self.labels is not None:
            img_id_int = int(img_id)
            label_row = self.labels[self.labels['data'] == img_id_int]
            if len(label_row) > 0:
                fovea_x = float(label_row['Fovea_X'].values[0])
                fovea_y = float(label_row['Fovea_Y'].values[0])
                
                # 如果不是(0,0)，则添加到关键点
                if fovea_x > 0 or fovea_y > 0:
                    keypoints.append((fovea_x, fovea_y))
                    has_label = True
        
        # 应用数据增强（同时处理图像和坐标）
        if self.transform:
            transformed = self.transform(image=image, keypoints=keypoints)
            image = transformed['image']
            transformed_kps = transformed['keypoints']
        
        # 处理热图
        heatmap = torch.zeros((1, self.heatmap_size, self.heatmap_size), dtype=torch.float32)
        
        if self.labels is not None:
            if has_label and len(transformed_kps) > 0:
                # 获取变换后的坐标 (已经是Resize到img_size后的坐标了)
                tx, ty = transformed_kps[0]
                
                # 缩放到热图尺寸
                heatmap_x = tx * (self.heatmap_size / self.img_size)
                heatmap_y = ty * (self.heatmap_size / self.img_size)
                
                # 生成热图
                heatmap_np = self._generate_heatmap(
                    (heatmap_x, heatmap_y), 
                    self.heatmap_size, 
                    self.heatmap_size
                )
                heatmap = torch.from_numpy(heatmap_np).unsqueeze(0).float()
            
            # 计算缩放比例 (用于后期恢复)
            width_scale = self.img_size / orig_width
            height_scale = self.img_size / orig_height
            
            return image, heatmap, img_id, (orig_width, orig_height), (width_scale, height_scale)
        else:
            # 测试集
            width_scale = self.img_size / orig_width
            height_scale = self.img_size / orig_height
            return image, img_id, (orig_width, orig_height), (width_scale, height_scale)

# ========== 4. 从热图提取坐标的函数 ==========
def heatmap_to_coords(heatmap, original_size, img_size=384, heatmap_size=96, threshold=0.1):
    """
    将热图转换为原始图像坐标
    Args:
        heatmap: 预测的热图 [1, H, W]
        original_size: 原始图像尺寸 (width, height)
        img_size: 网络输入尺寸
        heatmap_size: 热图尺寸
        threshold: 峰值阈值，低于此值认为不可见
    Returns:
        pred_x, pred_y: 原始图像坐标
    """
    # 确保heatmap是numpy数组
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.detach().cpu().numpy()
    
    heatmap = heatmap.squeeze()
    
    # 检查最大值
    max_val = np.max(heatmap)
    if max_val < threshold:
        return 0.0, 0.0
        
    # 找到热图最大值位置
    y_int, x_int = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    
    # --- 新增：亚像素精度优化 (Sub-pixel Refinement) ---
    # 使用重心法 (Center of Mass) 在峰值周围 5x5 窗口内计算精确坐标
    # 这能突破 96x96 网格的限制，获得更平滑的坐标
    r = 2 # 半径，对应 5x5 窗口
    y_start = max(0, y_int - r)
    y_end = min(heatmap.shape[0], y_int + r + 1)
    x_start = max(0, x_int - r)
    x_end = min(heatmap.shape[1], x_int + r + 1)
    
    patch = heatmap[y_start:y_end, x_start:x_end]
    patch_sum = np.sum(patch)
    
    if patch_sum > 0:
        # 创建网格坐标
        yy, xx = np.meshgrid(np.arange(y_start, y_end), np.arange(x_start, x_end), indexing='ij')
        
        # 计算重心
        y_sub = np.sum(yy * patch) / patch_sum
        x_sub = np.sum(xx * patch) / patch_sum
    else:
        y_sub, x_sub = y_int, x_int
    
    # 将热图坐标转换为网络输入尺寸坐标
    pred_x = x_sub * (img_size / heatmap_size)
    pred_y = y_sub * (img_size / heatmap_size)
    
    # 将网络输入尺寸坐标转换为原始图像坐标
    orig_width, orig_height = original_size
    width_scale = img_size / orig_width
    height_scale = img_size / orig_height
    
    pred_x_orig = pred_x / width_scale
    pred_y_orig = pred_y / height_scale
    
    # 确保坐标在图像范围内
    pred_x_orig = max(0, min(pred_x_orig, orig_width - 1))
    pred_y_orig = max(0, min(pred_y_orig, orig_height - 1))
    
    return pred_x_orig, pred_y_orig

# ========== 5. 训练函数 ==========
def train_unet_model(fold=None, train_paths=None, val_paths=None):
    """训练UNet模型"""
    print(f"\n{'='*50}")
    print(f"训练 {'第{}折'.format(fold+1) if fold is not None else '模型'}")
    print(f"{'='*50}")

    # 创建数据集 (开启数据扩充，5倍数据量)
    train_dataset = FoveaHeatmapDataset(train_paths, df_train, is_train=True, img_size=384, heatmap_size=96, expand_factor=5)
    val_dataset = FoveaHeatmapDataset(val_paths, df_train, is_train=False, img_size=384, heatmap_size=96)

    # 创建数据加载器
    batch_size = 8
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
    )

    # 初始化模型
    # 初始化模型
    model = UNet(n_classes=1, output_size=96, backbone='resnet18').to(device)
    
    # 计算可训练参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"UNet ({model.__class__.__name__}) 总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    # 定义损失函数和优化器
    # 使用MSE损失，因为热图回归是回归问题
    criterion = nn.MSELoss()
    
    # 使用Adam优化器 (调整参数)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    
    # 学习率调度: 使用 CosineAnnealingLR
    # T_max=num_epochs, eta_min=1e-6
    num_epochs = 50 # 数据扩充了5倍，epoch可以减少一些，或者保持50
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    
    # 训练循环
    best_pixel_error = float('inf')
    patience_counter = 0
    patience = 10
    
    train_losses = []
    val_losses = []
    pixel_errors = []
    coord_mses = [] # 新增：记录坐标MSE
    
    best_coord_mse = float('inf') # 新增：最佳坐标MSE
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # 训练阶段
        model.train()
        train_loss = 0.0
        batch_count = 0
        
        for batch_idx, (images, heatmaps, img_ids, img_sizes, scales) in enumerate(train_loader):
            images = images.to(device)
            heatmaps = heatmaps.to(device)
            
            # 前向传播
            optimizer.zero_grad()
            outputs = model(images)
            
            # 计算损失
            loss = criterion(outputs, heatmaps)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            batch_count += 1
            
            # 每批次打印一次进度
            if (batch_idx + 1) % 5 == 0:
                avg_loss = train_loss / batch_count
                print(f"  批次 {batch_idx+1}/{len(train_loader)}, 当前损失: {avg_loss:.6f}")
        
        epoch_train_loss = train_loss / max(batch_count, 1)
        train_losses.append(epoch_train_loss)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        batch_count = 0
        epoch_pixel_errors = []
        
        # 用于计算坐标MSE
        total_squared_error = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for images, heatmaps, img_ids, img_sizes, scales in val_loader:
                images = images.to(device)
                heatmaps = heatmaps.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, heatmaps)
                
                val_loss += loss.item()
                batch_count += 1
                
                # 计算像素误差和坐标MSE
                for i in range(len(outputs)):
                    # 从热图提取预测坐标
                    pred_heatmap = outputs[i]
                    orig_size = (img_sizes[0][i].item(), img_sizes[1][i].item())
                    pred_x, pred_y = heatmap_to_coords(pred_heatmap, orig_size, threshold=0.1)
                    
                    # 获取真实坐标
                    true_heatmap = heatmaps[i]
                    true_x, true_y = heatmap_to_coords(true_heatmap, orig_size, threshold=0.1) # 真实热图也用同样逻辑提取
                    
                    # 计算欧氏距离 (像素误差)
                    pixel_error = np.sqrt((pred_x - true_x)**2 + (pred_y - true_y)**2)
                    epoch_pixel_errors.append(pixel_error)
                    
                    # 计算坐标MSE (Kaggle指标: X和Y分开计算均方误差)
                    # 提交格式是两行，所以每个样本贡献2个值的误差
                    total_squared_error += (pred_x - true_x)**2 + (pred_y - true_y)**2
                    total_samples += 2
        
        epoch_val_loss = val_loss / max(batch_count, 1)
        val_losses.append(epoch_val_loss)
        
        avg_pixel_error = np.mean(epoch_pixel_errors)
        pixel_errors.append(avg_pixel_error)
        
        # 计算平均坐标MSE
        avg_coord_mse = total_squared_error / max(total_samples, 1)
        coord_mses.append(avg_coord_mse)
        
        print(f"训练损失: {epoch_train_loss:.6f}, 验证损失: {epoch_val_loss:.6f}")
        print(f"平均像素误差: {avg_pixel_error:.2f} 像素")
        print(f"坐标MSE (Kaggle指标): {avg_coord_mse:.4f}")
        
        # 学习率调度 (CosineAnnealing不需要传入metrics)
        scheduler.step()
        
        # 保存最佳模型（基于坐标MSE）
        if avg_coord_mse < best_coord_mse:
            best_coord_mse = avg_coord_mse
            best_pixel_error = avg_pixel_error # 更新对应的像素误差用于记录
            model_path = f'/kaggle/working/best_unet_model_fold{fold+1}.pth' if fold is not None else '/kaggle/working/best_unet_model.pth'
            torch.save(model.state_dict(), model_path)
            print(f"  ✓ 保存最佳模型，坐标MSE: {avg_coord_mse:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"  ⓘ 验证误差未改善 ({patience_counter}/{patience})")
        
        # 早停
        if patience_counter >= patience:
            print(f"\n⚠️ 早停触发，已连续 {patience} 个epoch验证误差未改善")
            break
    
    # 加载最佳模型
    print(f"\n加载最佳模型权重 (MSE: {best_coord_mse:.4f})...")
    model_path = f'/kaggle/working/best_unet_model_fold{fold+1}.pth' if fold is not None else '/kaggle/working/best_unet_model.pth'
    model.load_state_dict(torch.load(model_path))
    
    print(f"\n最佳像素误差: {best_pixel_error:.2f} 像素")
    print(f"最佳坐标MSE: {best_coord_mse:.4f}")
    
    # 绘制训练曲线
    if fold is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        ax1.plot(train_losses, label='训练损失', linewidth=2)
        ax1.plot(val_losses, label='验证损失', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('损失 (MSE)')
        ax1.set_title(f'第{fold+1}折训练曲线')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(pixel_errors, label='像素误差', linewidth=2, color='red')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('像素误差')
        ax2.set_title(f'第{fold+1}折像素误差')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'/kaggle/working/unet_training_curve_fold{fold+1}.png', dpi=100, bbox_inches='tight')
        plt.show()
    
    return model, best_pixel_error

# ========== 6. 交叉验证训练 ==========
print("\n准备数据加载器...")

# 准备训练数据
train_image_paths = []
train_labels_info = []

for img_path in train_images:
    img_id = os.path.basename(img_path).split('.')[0]
    img_id_int = int(img_id)
    
    # 检查是否有对应的标签
    label_row = df_train[df_train['data'] == img_id_int]
    if len(label_row) > 0:
        train_image_paths.append(img_path)
        train_labels_info.append(img_id_int)

print(f"训练集: {len(train_image_paths)} 张图像")

# 5折交叉验证 (从3折增加到5折，利用更多数据进行训练)
print(f"\n开始5折交叉验证训练 (K=5)...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)

fold_pixel_errors = []
trained_models = []

for fold, (train_idx, val_idx) in enumerate(kf.split(train_image_paths)):
    # 划分当前折的训练/验证集
    train_paths = [train_image_paths[i] for i in train_idx]
    val_paths = [train_image_paths[i] for i in val_idx]
    
    print(f"\n折 {fold+1}/5: {len(train_paths)} 训练, {len(val_paths)} 验证")
    
    # 训练模型
    model, best_pixel_error = train_unet_model(fold, train_paths, val_paths)
    fold_pixel_errors.append(best_pixel_error)
    trained_models.append(model)

print(f"\n各折最佳像素误差: {fold_pixel_errors}")
print(f"平均像素误差: {np.mean(fold_pixel_errors):.2f} 像素")

# ========== 7. 在测试集上预测 ==========
print("\n在测试集上进行集成预测...")

# 创建测试数据集
test_dataset = FoveaHeatmapDataset(test_images, None, is_train=False, img_size=384, heatmap_size=96)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=2)

# 收集所有模型的预测
fold_predictions = []

for fold_idx, model in enumerate(trained_models):
    print(f"\n使用第{fold_idx+1}折模型进行预测...")
    model.eval()
    test_preds = {}
    
    with torch.no_grad():
        for batch in test_loader:
            if len(batch) == 4:  # 测试集没有标签
                images, img_ids, img_sizes, scales = batch
            
            images = images.to(device)
            
            # TTA: Test Time Augmentation
            # 1. 原始图像预测
            outputs = model(images)
            
            # 2. 水平翻转预测
            images_hflip = torch.flip(images, [3])
            outputs_hflip = model(images_hflip)
            outputs_hflip = torch.flip(outputs_hflip, [3]) # 翻转回来
            
            # 3. 垂直翻转预测
            images_vflip = torch.flip(images, [2])
            outputs_vflip = model(images_vflip)
            outputs_vflip = torch.flip(outputs_vflip, [2]) # 翻转回来
            
            # 4. 对角翻转 (Transpose / Swap Axes) 相当于 x,y 互换
            images_trans = images.transpose(2, 3)
            outputs_trans = model(images_trans)
            outputs_trans = outputs_trans.transpose(2, 3) # 换回来
            
            # 平均结果 (4路TTA)
            outputs = (outputs + outputs_hflip + outputs_vflip + outputs_trans) / 4.0
            
            widths = img_sizes[0]
            heights = img_sizes[1]
            
            for i in range(len(outputs)):
                img_id = img_ids[i]
                width = widths[i].item() if torch.is_tensor(widths[i]) else widths[i]
                height = heights[i].item() if torch.is_tensor(heights[i]) else heights[i]
                
                pred_heatmap = outputs[i]
                orig_size = (width, height)
                pred_x, pred_y = heatmap_to_coords(pred_heatmap, orig_size, threshold=0.1)
                
                if img_id not in test_preds:
                    test_preds[img_id] = []
                test_preds[img_id].append((pred_x, pred_y))
    
    fold_predictions.append(test_preds)
    print(f"  第{fold_idx+1}折完成，预测了{len(test_preds)}张图像")

# 集成预测：取平均值
print("\n进行集成预测（取平均值）...")
final_predictions = {}

# 获取所有图像ID
all_img_ids = set()
for fold_pred in fold_predictions:
    all_img_ids.update(fold_pred.keys())

sorted_ids = sorted(all_img_ids, key=lambda x: int(x))

for img_id in sorted_ids:
    x_values = []
    y_values = []
    
    for fold_pred in fold_predictions:
        if img_id in fold_pred:
            for pred in fold_pred[img_id]:
                x_values.append(pred[0])
                y_values.append(pred[1])
    
    # 取平均值作为最终预测
    if x_values and y_values:
        final_x = np.mean(x_values)
        final_y = np.mean(y_values)
        final_predictions[img_id] = (final_x, final_y)
        print(f"  ID {img_id}: X={final_x:.1f}, Y={final_y:.1f}")

print(f"\n已为 {len(final_predictions)} 张测试图像生成集成预测")

# ========== 8. 生成提交文件 ==========
print("\n生成提交文件...")

# 创建提交文件内容
submission_lines = ['ImageID,value']

# 按图像ID排序
sorted_ids = sorted(final_predictions.keys(), key=lambda x: int(x))

for img_id in sorted_ids:
    pred_x, pred_y = final_predictions[img_id]
    
    # 格式要求：去除前导零
    clean_id = img_id.lstrip('0')
    if clean_id == '':
        clean_id = '0'
    
    # 添加X坐标
    submission_lines.append(f"{clean_id}_Fovea_X,{pred_x:.2f}")
    # 添加Y坐标
    submission_lines.append(f"{clean_id}_Fovea_Y,{pred_y:.2f}")

# 写入文件
submission_path = '/kaggle/working/unet_ensemble_submission.csv'
with open(submission_path, 'w') as f:
    f.write('\n'.join(submission_lines))

print(f"提交文件已保存: {submission_path}")

# 验证提交文件格式
print("\n验证提交文件格式...")
try:
    submission_df = pd.read_csv(submission_path)
    print(f"提交文件行数: {len(submission_df)} (应为 {len(test_images)*2 + 1} 行)")
    print(f"提交文件列名: {list(submission_df.columns)}")
    print("前5行数据:")
    print(submission_df.head())
    
    # 检查是否有重复的ImageID
    if submission_df['ImageID'].duplicated().any():
        print("⚠️ 警告: 提交文件中有重复的ImageID!")
    else:
        print("✓ ImageID唯一性检查通过")
        
    # 检查是否有缺失值
    if submission_df['value'].isnull().any():
        print("⚠️ 警告: 提交文件中有缺失值!")
    else:
        print("✓ 缺失值检查通过")
        
except Exception as e:
    print(f"提交文件验证错误: {e}")

print("=" * 60)

# ========== 9. 可视化测试集预测 ==========
print("\n可视化测试集预测结果...")

fig, axes = plt.subplots(2, 4, figsize=(18, 9))

for i, img_id in enumerate(sorted_ids[:8]):
    img_path = os.path.join(TEST_IMG_DIR, f"{img_id}.jpg")
    
    if os.path.exists(img_path):
        img = Image.open(img_path)
        
        row, col = i // 4, i % 4
        axes[row, col].imshow(img)
        
        if img_id in final_predictions:
            pred_x, pred_y = final_predictions[img_id]
            
            # 绘制预测点
            axes[row, col].scatter(pred_x, pred_y, c='red', s=100, marker='x', 
                                  linewidths=3, label='预测')
            
            # 绘制图像中心作为参考
            center_x, center_y = img.size[0] / 2, img.size[1] / 2
            axes[row, col].scatter(center_x, center_y, c='green', s=50, 
                                  marker='o', alpha=0.5, label='中心')
            
            axes[row, col].set_title(f'ID: {img_id}\nX={pred_x:.0f}, Y={pred_y:.0f}')
            axes[row, col].legend(loc='upper right', fontsize=8)
            axes[row, col].axis('off')

plt.tight_layout()
plt.savefig('/kaggle/working/unet_test_predictions.png', dpi=100, bbox_inches='tight')
plt.show()

# ========== 10. 可视化热图示例 ==========
print("\n可视化热图示例...")

# 选择一个训练样本
sample_idx = 0
sample_dataset = FoveaHeatmapDataset([train_image_paths[sample_idx]], df_train, is_train=False, img_size=384, heatmap_size=96)
sample_image, sample_heatmap, sample_id, sample_size, sample_scales = sample_dataset[0]

# 加载一个训练好的模型进行预测
if trained_models:
    model = trained_models[0]
    model.eval()
    with torch.no_grad():
        pred_heatmap = model(sample_image.unsqueeze(0).to(device))
        pred_heatmap = pred_heatmap.squeeze().cpu().numpy()
    
    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 原始图像
    sample_image_np = sample_image.permute(1, 2, 0).numpy()
    sample_image_np = (sample_image_np - sample_image_np.min()) / (sample_image_np.max() - sample_image_np.min())
    axes[0].imshow(sample_image_np)
    axes[0].set_title('输入图像')
    axes[0].axis('off')
    
    # 真实热图
    true_heatmap = sample_heatmap.squeeze().numpy()
    axes[1].imshow(true_heatmap, cmap='hot')
    axes[1].set_title('真实热图')
    axes[1].axis('off')
    
    # 预测热图
    axes[2].imshow(pred_heatmap, cmap='hot')
    axes[2].set_title('预测热图')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig('/kaggle/working/heatmap_example.png', dpi=100, bbox_inches='tight')
    plt.show()

# ========== 11. 总结 ==========
print("\n" + "=" * 60)
print("UNet模型训练完成!")
print("=" * 60)

print(f"\n模型性能总结:")
print(f"- 各折最佳像素误差: {fold_pixel_errors}")
print(f"- 平均像素误差: {np.mean(fold_pixel_errors):.2f} 像素")
print(f"- 测试集预测数: {len(final_predictions)}")

print(f"\nUNet优势:")
print("1. 编码器-解码器结构，适合密集预测任务")
print("2. 跳跃连接保留空间信息，防止梯度消失")
print("3. 热图回归对坐标误差更鲁棒")
print("4. 可以学习到更多的上下文信息")

print(f"\n预期改进:")
print("✓ 预计MSE得分能显著低于149分")
print("✓ 通过热图回归提高定位精度")
print("✓ UNet结构更适合医学图像分析")

print("\n代码执行完成!")


