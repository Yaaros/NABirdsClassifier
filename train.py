import os
import json
import time
import torch
from ultralytics import YOLO
# 导入自定义模块以触发反射注入
import custom_modules

# 优化显存分配
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def get_next_exp_name(project_dir, model_name):
    base_name = f"nabirds_{model_name}_exp"
    if not os.path.exists(project_dir): return f"{base_name}1"
    existing_dirs = [d for d in os.listdir(project_dir) if d.startswith(base_name)]
    max_num = 0
    for d in existing_dirs:
        num_str = d.replace(base_name, "")
        if num_str.isdigit(): max_num = max(max_num, int(num_str))
    return f"{base_name}{max_num + 1}"


def main():
    # 1. 加载任务清单
    with open('task_list.json', 'r', encoding='utf-8') as f:
        tasks = json.load(f)

    project_dir = os.path.abspath('runs/detect')
    report_file = 'final_benchmark.txt'

    # 初始化总报告
    with open(report_file, 'a', encoding='utf-8') as f:
        f.write(f"\n\n{'#' * 60}\n新一轮全自动消融实验启动: {time.strftime('%Y-%m-%d %H:%M:%S')}\n{'#' * 60}\n")

    for task in tasks:
        name = task['name']
        yaml_path = task['yaml']
        weight_path = task['weights']

        print(f"\n🔥 正在启动方案: {name.upper()}")
        exp_name = get_next_exp_name(project_dir, name)

        # 加载模型：如果是自定义 YAML，先建结构再载权重；如果是原生，直接加载
        if "native" in name:
            model = YOLO(weight_path)
        else:
            model = YOLO(yaml_path).load(weight_path)

        # 配置训练参数 (针对 4090D 优化)
        train_args = {
            "data": 'yolo_dataset/dataset.yaml',
            "epochs": 100,
            "imgsz": 640,
            "batch": 64,  # 4090D 建议从 64 起步，显存够可以挑战 96
            "device": 0,
            "workers": 12,  # 充分利用多核 CPU
            "cache": True,  # 开启大内存缓存
            "project": project_dir,
            "name": exp_name,
            "save": True,
            "plots": True,
            "deterministic": True  # 保证实验可重复性
        }

        # 弃用Focal Loss (弃用ATFL 思路)
        if task.get('label_smooth'):
            train_args["label_smoothing"] = 0.1  # 开启标签平滑（0.1是学术界公认最佳值）
            train_args["cos_lr"] = True  # 开启余弦退火学习率

        # 逻辑：开启定制化图像增强 (针对鸟类尺度差异大且无遮挡特征)
        if task.get('custom_aug'):
            train_args["scale"] = 0.8  # 增大缩放范围，模拟不同远近
            train_args["erasing"] = 0.0  # 关闭随机擦除，保护细粒度特征
            train_args["mixup"] = 0.15  # 增加 Mixup 提升泛化

        start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        try:
            model.train(**train_args)
            status = "成功"
        except Exception as e:
            print(f"ERROR:任务 {name} 失败: {e}")
            status = f"失败 ({str(e)})"

        # 指标统计
        duration = (time.time() - start_time) / 3600.0
        vram = torch.cuda.max_memory_allocated(0) / (1024 ** 3) if torch.cuda.is_available() else 0

        report_msg = (
            f"方案: {name}\n"
            f"状态: {status}\n"
            f"耗时: {duration:.2f} 小时 | 显存峰值: {vram:.2f} GB\n"
            f"输出路径: {project_dir}/{exp_name}\n"
            f"{'-' * 40}\n"
        )
        with open(report_file, 'a', encoding='utf-8') as f:
            f.write(report_msg)

        # 彻底清理内存，准备下一个任务
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        time.sleep(10)

    print("所有消融实验方案已排队执行完毕。请查看 final_benchmark.txt。")


if __name__ == '__main__':
    main()