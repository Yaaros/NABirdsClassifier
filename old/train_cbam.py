import os
import time
import torch
import torch.nn as nn
from ultralytics import YOLO

# 缓解显存碎片化问题
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


# ==============================================================================
# 手动实现 CBAM (Convolutional Block Attention Module) 核心算法
# ==============================================================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.f1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu = nn.ReLU()
        self.f2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.f2(self.relu(self.f1(self.avg_pool(x))))
        max_out = self.f2(self.relu(self.f1(self.max_pool(x))))
        out = self.sigmoid(avg_out + max_out)
        return x * out


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.conv1(x_cat))
        return x * out


class CBAM(nn.Module):
    def __init__(self, c1, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(c1, ratio)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        out = self.channel_attention(x)
        out = self.spatial_attention(out)
        return out


# ==============================================================================
# 使用 "Monkey-Patch" 技术将 CBAM 强行注入 Ultralytics 内部(其实就是反射)
# ==============================================================================
import ultralytics.nn.tasks as tasks

# 伪装模块来源，确保保存权重 (best.pt) 时不会因为跨模块导致反序列化失败
CBAM.__module__ = 'ultralytics.nn.tasks'
# 将 CBAM 注入到 tasks.py 的全局字典中，完美欺骗 globals()[m]
tasks.CBAM = CBAM

def get_next_exp_name(project_dir, model_name):
    base_name = f"nabirds_{model_name}_exp"
    if not os.path.exists(project_dir):
        return f"{base_name}1"
    existing_dirs = [d for d in os.listdir(project_dir) if d.startswith(base_name)]
    max_num = 0
    for d in existing_dirs:
        num_str = d.replace(base_name, "")
        if num_str.isdigit():
            max_num = max(max_num, int(num_str))
    return f"{base_name}{max_num + 1}"


def main():
    model_alias = "yolov8s_cbam"
    yaml_config = "yolov8s-cbam.yaml"

    # 绝对路径
    project_dir = os.path.abspath('../runs/detect')
    report_file = '../benchmark_report.txt'

    print(f"\n 准备启动改进版模型训练: {model_alias.upper()}")

    exp_name = get_next_exp_name(project_dir, model_alias)

    # ================= 核心启动逻辑 =================
    # 1. 框架此时会去读 yaml，并成功找到刚刚注入的 CBAM
    model = YOLO(yaml_config)
    # 2. 继承官方预训练权重（只会加载基础卷积层，跳过新加的 CBAM 层重新学习）
    model.load('yolov8s.pt')

    start_time = time.time()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    try:
        model.train(
            data='yolo_dataset/dataset.yaml',
            epochs=100,
            imgsz=640,
            batch=32,
            device=0,
            workers=8,
            cache=True,
            project=project_dir,
            name=exp_name,
            save=True,
            plots=True
        )
        status = "成功"
    except Exception as e:
        print(f"ERROR: {model_alias} 训练发生错误: {str(e)}")
        status = f"失败 ({str(e)})"

    end_time = time.time()
    total_hours = (end_time - start_time) / 3600.0
    peak_vram_gb = 0
    if torch.cuda.is_available():
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    report_msg = (
        f"模型: {model_alias}\n"
        f"实验目录: {project_dir}/{exp_name}\n"
        f"训练状态: {status}\n"
        f"总耗时: {total_hours:.2f} 小时\n"
        f"显存峰值占用: {peak_vram_gb:.2f} GB\n"
        f"{'-' * 40}\n"
    )
    print(f"\n {model_alias} 性能统计:\n{report_msg}")

    with open(report_file, 'a', encoding='utf-8') as f:
        f.write(report_msg)

    print("改进版模型训练完毕！")


if __name__ == '__main__':
    main()