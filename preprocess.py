import os
import shutil
from tqdm import tqdm
import yaml

# ================= 配置路径 =================
ARCHIVE_DIR = './archive'  # 原始数据集目录
YOLO_DIR = './yolo_dataset'  # 转换后的YOLO格式输出目录

# 创建 YOLO 标准目录结构
for split in ['train', 'val']:
    os.makedirs(os.path.join(YOLO_DIR, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(YOLO_DIR, 'labels', split), exist_ok=True)

# ================= 1. 读取所有标注文件 =================
print("正在解析 NABirds 原始文本文件...")


def load_txt_to_dict(filename, value_type=str, is_list=False):
    result = {}
    with open(os.path.join(ARCHIVE_DIR, filename), 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if not parts: continue
            key = parts[0]
            if is_list:
                result[key] = [value_type(x) for x in parts[1:]]
            else:
                # 处理类名中可能包含空格的情况
                result[key] = value_type(' '.join(parts[1:]))
    return result


images_paths = load_txt_to_dict('images.txt')
image_sizes = load_txt_to_dict('sizes.txt', int, is_list=True)
bounding_boxes = load_txt_to_dict('bounding_boxes.txt', float, is_list=True)
image_labels = load_txt_to_dict('image_class_labels.txt')
train_test_split = load_txt_to_dict('train_test_split.txt', int)
class_names_raw = load_txt_to_dict('classes.txt')

# ================= 2. 类别 ID 重映射 =================
# NABirds 的 class_id 是字符串数字，且并不一定连续(0~554)
# YOLO 需要连续的 0 ~ N-1 整数索引，所以我们做一个映射字典
unique_class_ids = sorted(list(set(image_labels.values())), key=lambda x: int(x))
class_id_to_yolo_index = {cls_id: i for i, cls_id in enumerate(unique_class_ids)}
yolo_index_to_class_name = {i: class_names_raw[cls_id] for cls_id, i in class_id_to_yolo_index.items()}

# ================= 3. 开始转换与文件搬运 =================
print(f"共发现 {len(images_paths)} 张图像，准备进行 YOLO 格式转换...")

# 计数器
success_count = 0

for img_id, img_rel_path in tqdm(images_paths.items(), desc="处理进度"):
    # 提取信息
    width, height = image_sizes[img_id]
    x_min, y_min, w_box, h_box = bounding_boxes[img_id]
    original_cls_id = image_labels[img_id]
    yolo_cls_index = class_id_to_yolo_index[original_cls_id]
    is_train = train_test_split[img_id]

    split_dir = 'train' if is_train == 1 else 'val'

    # 坐标归一化 (YOLO要求：x_center, y_center, w_norm, h_norm，均为 0~1 的浮点数)
    x_center = (x_min + w_box / 2.0) / width
    y_center = (y_min + h_box / 2.0) / height
    w_norm = w_box / width
    h_norm = h_box / height

    # 限制在 0~1 之间，防止原始标注出现越界错误
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    w_norm = max(0.0, min(1.0, w_norm))
    h_norm = max(0.0, min(1.0, h_norm))

    # 生成 YOLO 标签字符串
    yolo_label_str = f"{yolo_cls_index} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"

    # 确定文件名 (去掉前缀目录，只保留 UUID.jpg)
    img_filename = os.path.basename(img_rel_path)
    txt_filename = img_filename.replace('.jpg', '.txt').replace('.png', '.txt')

    # 拷贝图像
    src_img_path = os.path.join(ARCHIVE_DIR, 'images', img_rel_path)
    dst_img_path = os.path.join(YOLO_DIR, 'images', split_dir, img_filename)

    if not os.path.exists(src_img_path):
        continue  # 如果原图丢失则跳过

    shutil.copy2(src_img_path, dst_img_path)

    # 写入标签文件
    dst_txt_path = os.path.join(YOLO_DIR, 'labels', split_dir, txt_filename)
    with open(dst_txt_path, 'w', encoding='utf-8') as f:
        f.write(yolo_label_str + '\n')

    success_count += 1

# ================= 4. 生成 dataset.yaml 配置文件 =================
print("\n正在生成 YOLO 配置文件 dataset.yaml ...")
yaml_data = {
    'path': os.path.abspath(YOLO_DIR).replace('\\', '/'),  # 绝对路径
    'train': 'images/train',
    'val': 'images/val',
    'nc': len(yolo_index_to_class_name),
    'names': yolo_index_to_class_name
}

with open(os.path.join(YOLO_DIR, 'dataset.yaml'), 'w', encoding='utf-8') as f:
    yaml.dump(yaml_data, f, allow_unicode=True, sort_keys=False)

print(f"\n数据清洗与转换完成！共成功处理 {success_count} 张图片。")
print(f"所有数据已保存在: {os.path.abspath(YOLO_DIR)}")
print(f"请检查 {YOLO_DIR}/dataset.yaml 是否生成成功。")