"""
UAV目标检测 - YOLOv8训练脚本
功能：VOC XML → YOLO格式转换 + 数据集划分 + 模型训练
"""

import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from tqdm import tqdm

# 11类目标
CLASSES = ['car', 'suv', 'van', 'bus', 'freight_car', 'truck',
           'motorcycle', 'trailer', 'excavator', 'crane', 'tank_truck']

# 数据路径
SRC_IMAGES = '/home/tim/ATR_UMOD/database/images'
SRC_LABELS = '/home/tim/ATR_UMOD/database/labels'
DST_ROOT = '/home/tim/ATR_UMOD/dataset'

# 划分比例 7:2:1
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
TEST_RATIO = 0.1


def parse_voc_xml(xml_path, img_width=640, img_height=512):
    """
    解析VOC XML，提取robndbox水平框
    返回: list of (class_id, x_center, y_center, width, height) 归一化
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    annotations = []

    for obj in root.findall('object'):
        name = obj.find('name').text
        if name not in CLASSES:
            continue

        class_id = CLASSES.index(name)

        # 读取robndbox
        robndbox = obj.find('robndbox')
        if robndbox is not None:
            cx = float(robndbox.find('cx').text)
            cy = float(robndbox.find('cy').text)
            w = float(robndbox.find('w').text)
            h = float(robndbox.find('h').text)

            # 计算水平框左上角和右下角
            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2

            # 裁剪到图像边界
            x1 = max(0, min(x1, img_width))
            y1 = max(0, min(y1, img_height))
            x2 = max(0, min(x2, img_width))
            y2 = max(0, min(y2, img_height))

            # 转换为YOLO格式 (归一化的中心点 + 宽高)
            x_center = (x1 + x2) / 2 / img_width
            y_center = (y1 + y2) / 2 / img_height
            bbox_width = (x2 - x1) / img_width
            bbox_height = (y2 - y1) / img_height

            annotations.append((class_id, x_center, y_center, bbox_width, bbox_height))

    return annotations


def convert_and_split():
    """将VOC XML转换为YOLO格式，并划分数据集"""
    print("=== Step 1: 数据格式转换与划分 ===")

    # 获取所有图像文件
    image_files = sorted([f for f in os.listdir(SRC_IMAGES) if f.endswith('.jpg')])
    print(f"总图像数: {len(image_files)}")

    # 打乱并划分
    random.seed(42)
    random.shuffle(image_files)

    n_total = len(image_files)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)

    train_files = image_files[:n_train]
    val_files = image_files[n_train:n_train + n_val]
    test_files = image_files[n_train + n_val:]

    print(f"训练集: {len(train_files)}, 验证集: {len(val_files)}, 测试集: {len(test_files)}")

    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }

    # 转换并保存
    for split_name, files in splits.items():
        print(f"\n处理 {split_name} 集 ({len(files)} 图像)...")

        img_dst = Path(DST_ROOT) / 'images' / split_name
        label_dst = Path(DST_ROOT) / 'labels' / split_name

        for fname in tqdm(files, desc=split_name):
            # 复制图像
            src_img = os.path.join(SRC_IMAGES, fname)
            dst_img = img_dst / fname
            if not dst_img.exists():
                shutil.copy(src_img, dst_img)

            # 转换标注
            xml_name = fname.replace('.jpg', '.xml')
            src_xml = os.path.join(SRC_LABELS, xml_name)

            if os.path.exists(src_xml):
                annotations = parse_voc_xml(src_xml)

                # 写入YOLO格式
                label_file = label_dst / (fname.replace('.jpg', '.txt'))
                with open(label_file, 'w') as f:
                    for ann in annotations:
                        f.write(f"{ann[0]} {ann[1]:.6f} {ann[2]:.6f} {ann[3]:.6f} {ann[4]:.6f}\n")

    print("\n数据转换完成!")


def create_dataset_yaml():
    """创建YOLO数据集配置文件"""
    yaml_content = f"""# UAV目标检测数据集
path: {DST_ROOT}
train: images/train
val: images/val
test: images/test

# 类别数
nc: {len(CLASSES)}

# 类别名称
names:
"""
    for i, cls in enumerate(CLASSES):
        yaml_content += f"  {i}: {cls}\n"

    yaml_path = Path(DST_ROOT) / 'dataset.yaml'
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"\n数据集配置文件: {yaml_path}")
    return str(yaml_path)


def train_yolo(yaml_path):
    """训练YOLOv8模型"""
    print("\n=== Step 2: 开始训练 YOLOv8m ===")

    from ultralytics import YOLO

    # 加载预训练模型
    model = YOLO('yolov8m.pt')

    # 训练
    # batch_size: 8G显存用8, 32G服务器用32
    # imgsize: 640 (YOLO会自动填充为方形)
    results = model.train(
        data=yaml_path,
        epochs=100,
        imgsz=640,
        batch=8,  # 根据显存调整，8G显存用8
        device=0,  # 使用GPU
        project='runs/detect',
        name='train',
        exist_ok=True,
        pretrained=True,
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        verbose=True,
    )

    print(f"\n训练完成! 最佳模型: runs/detect/train/weights/best.pt")
    return results


if __name__ == '__main__':
    # Step 1: 转换数据
    convert_and_split()

    # Step 2: 创建配置文件
    yaml_path = create_dataset_yaml()

    # Step 3: 训练模型
    train_yolo(yaml_path)
