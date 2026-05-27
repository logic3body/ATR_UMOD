"""
UAV目标检测 - YOLOv8推理脚本
功能：加载模型，对测试集图像推理，输出水平框结果
"""

import os
import json
from pathlib import Path
from ultralytics import YOLO

# 11类目标
CLASSES = ['car', 'suv', 'van', 'bus', 'freight_car', 'truck',
           'motorcycle', 'trailer', 'excavator', 'crane', 'tank_truck']

# 路径配置
MODEL_PATH = 'runs/detect/train/weights/best.pt'  # 训练产生的最佳模型
TEST_IMAGES = '/home/tim/ATR_UMOD/dataset/images/test'
OUTPUT_DIR = '/home/tim/ATR_UMOD/predictions'


def predict():
    """对测试集图像进行推理"""
    print("=== UAV目标检测 - 推理 ===")

    # 加载模型
    print(f"加载模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    # 获取测试集图像
    test_images = sorted([f for f in os.listdir(TEST_IMAGES) if f.endswith('.jpg')])
    print(f"测试集图像数: {len(test_images)}")

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 存储所有预测结果
    all_results = []

    # 推理
    print("开始推理...")
    for img_name in test_images:
        img_path = os.path.join(TEST_IMAGES, img_name)

        # 推理
        results = model(img_path, verbose=False)

        # 提取结果
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # 获取类别、置信度、边界框
                    cls_id = int(box.cls.cpu().numpy()[0])
                    conf = float(box.conf.cpu().numpy()[0])
                    xyxy = box.xyxy[0].cpu().numpy()  # x1, y1, x2, y2

                    # 获取类别名称
                    cls_name = CLASSES[cls_id] if cls_id < len(CLASSES) else f"class_{cls_id}"

                    # 存储结果
                    # 格式: image_id, class_name, confidence, x1, y1, x2, y2
                    all_results.append({
                        'image_id': img_name,
                        'class': cls_name,
                        'class_id': cls_id,
                        'confidence': conf,
                        'x1': float(xyxy[0]),
                        'y1': float(xyxy[1]),
                        'x2': float(xyxy[2]),
                        'y2': float(xyxy[3])
                    })

        print(f"已处理: {img_name}, 累计结果: {len(all_results)}")

    # 保存原始预测结果（JSON格式，方便后续处理）
    output_json = os.path.join(OUTPUT_DIR, 'predictions_raw.json')
    with open(output_json, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n推理完成!")
    print(f"总检测数: {len(all_results)}")
    print(f"原始结果已保存: {output_json}")

    # 统计各类别检测数
    class_counts = {}
    for r in all_results:
        cls = r['class']
        class_counts[cls] = class_counts.get(cls, 0) + 1

    print("\n各类别检测数量:")
    for cls, cnt in sorted(class_counts.items()):
        print(f"  {cls}: {cnt}")

    return all_results


if __name__ == '__main__':
    predict()
