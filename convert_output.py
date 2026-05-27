"""
UAV目标检测 - 输出格式转换脚本
功能：将YOLO预测结果转换为提交格式
输出：按类别分别保存为 .txt 文件，每行格式：
      image_id confidence x1 y1 x2 y2 x3 y3 x4 y4
"""

import os
import json
from collections import defaultdict

# 11类目标
CLASSES = ['car', 'suv', 'van', 'bus', 'freight_car', 'truck',
           'motorcycle', 'trailer', 'excavator', 'crane', 'tank_truck']

# 路径配置
PREDICTIONS_JSON = '/home/tim/ATR_UMOD/predictions/predictions_raw.json'
OUTPUT_DIR = '/home/tim/ATR_UMOD/submission'


def horizontal_to_four_corners(x1, y1, x2, y2):
    """
    将水平框转换为四个角点（外接矩形）
    返回: (x1, y1), (x2, y1), (x2, y2), (x1, y2)
    """
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def convert_to_submission_format():
    """将预测结果转换为提交格式"""
    print("=== UAV目标检测 - 输出格式转换 ===")

    # 读取预测结果
    print(f"读取预测结果: {PREDICTIONS_JSON}")
    with open(PREDICTIONS_JSON, 'r') as f:
        predictions = json.load(f)

    print(f"总检测数: {len(predictions)}")

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 按类别分组
    results_by_class = defaultdict(list)
    for pred in predictions:
        cls = pred['class']
        image_id = pred['image_id']
        confidence = pred['confidence']

        # 获取水平框坐标
        x1 = pred['x1']
        y1 = pred['y1']
        x2 = pred['x2']
        y2 = pred['y2']

        # 转换为四个角点
        corners = horizontal_to_four_corners(x1, y1, x2, y2)
        x1, y1 = corners[0]
        x2, y2 = corners[1]
        x3, y3 = corners[2]
        x4, y4 = corners[3]

        # 存储: image_id, confidence, x1, y1, x2, y2, x3, y3, x4, y4
        results_by_class[cls].append(
            f"{image_id} {confidence:.6f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} {x3:.2f} {y3:.2f} {x4:.2f} {y4:.2f}"
        )

    # 保存各类别结果
    print("\n保存各类别检测结果:")
    for cls in CLASSES:
        output_file = os.path.join(OUTPUT_DIR, f"{cls}.txt")

        if cls in results_by_class:
            # 按image_id和confidence排序
            lines = sorted(results_by_class[cls])
            with open(output_file, 'w') as f:
                f.write('\n'.join(lines))
            print(f"  {cls}.txt: {len(lines)} 检测结果")
        else:
            # 无检测结果的类别创建空文件
            with open(output_file, 'w') as f:
                pass
            print(f"  {cls}.txt: 0 检测结果 (空文件)")

    print(f"\n提交文件夹: {OUTPUT_DIR}")
    print("完成!")


if __name__ == '__main__':
    convert_to_submission_format()
