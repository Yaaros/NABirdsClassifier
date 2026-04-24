import os
import json
import time
import torch
import shutil
import traceback
from ultralytics import YOLO

# 导入自定义模块以触发反射注入(去掉ADown注入，使用原生库)
import custom_modules

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def main():
    print("=" * 60)
    print("🔬 NABirds 训练可行性体检 (Dry-Run)")
    print("=" * 60)
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device Name: {torch.cuda.get_device_name(0)}")

    # 1. 加载任务清单
    try:
        with open('task_list.json', 'r', encoding='utf-8') as f:
            tasks = json.load(f)
    except FileNotFoundError:
        print("ERROR: 未找到 task_list.json 文件，请先在根目录创建。")
        return

    # 隔离测试目录，避免污染真实的 runs/detect
    dry_run_dir = '/root/autodl-tmp/runs/dry_run'

    for task in tasks:
        name = task['name']
        yaml_path = task['yaml']
        weight_path = task['weights']

        print(f"\n\n{'#' * 60}")
        print(f"START: 正在测试方案: {name.upper()}")
        print(f"{'#' * 60}")

        try:
            # ---------------- 阶段一：结构初始化与反序列化 ----------------
            print("--> [1/3] 测试模型初始化与预训练权重融合...")
            if "native" in name:
                model = YOLO(weight_path)
            else:
                model = YOLO(yaml_path).load(weight_path)
            print("✅ 模型结构解析与初始化成功！")

            # ---------------- 阶段二：计算图前向/反向传播测试 ----------------
            print("--> [2/3] 测试正向/反向传播与显存承载力 (Batch=64)...")

            # 使用真实训练的超参数，但极大缩减数据量
            test_args = {
                "data": '/root/autodl-tmp/yolo_dataset/dataset.yaml',
                "epochs": 1,  # 只跑 1 轮
                "fraction": 0.001,  # 绝招：只使用 0.1% 的数据集（瞬间跑完）
                "imgsz": 640,
                "batch": 64,  # ✨ 测试点：检测你现在的显卡能否抗住 64 的 Batch
                "device": 0,
                "workers": 8,
                "cache": False,  # 测试时不占用不必要的 RAM
                "project": dry_run_dir,
                "name": f"test_{name}",
                "save": False,  # ✨ 不保存 .pt 权重
                "val": False,  # ✨ 不做验证集评估
                "plots": False,  # ✨ 不画评估图表
            }

            if task.get('label_smooth'):
                test_args["label_smoothing"] = 0.1  # 开启标签平滑（0.1是学术界公认最佳值）
                test_args["cos_lr"] = True  # 开启余弦退火学习率
            if task.get('custom_aug'):
                test_args["scale"] = 0.8
                test_args["erasing"] = 0.0
                test_args["mixup"] = 0.15

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            # 启动测试级训练
            model.train(**test_args)

            if torch.cuda.is_available():
                peak_vram = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
                print(f"✅ 训练管道完全畅通！本次最高显存占用: {peak_vram:.2f} GB")

            print(f"🎉 方案 [{name}] 可行性测试 完美通过！")

        except Exception as e:
            # 拦截报错，打印全量堆栈日志，但不终止程序
            print(f"\nERROR: 致命错误：方案 [{name}] 测试崩溃！错误详情如下：")
            print("-" * 40)
            traceback.print_exc()
            print("-" * 40)
            print("👉 记录错误，跳过该方案，继续测试下一个...")

        finally:
            # ---------------- 阶段三：清理现场 ----------------
            print("--> [3/3] 清理现场与释放显存...")
            if 'model' in locals():
                del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 删除刚刚测试生成的临时文件夹
            test_dir = os.path.join(dry_run_dir, f"test_{name}")
            if os.path.exists(test_dir):
                try:
                    shutil.rmtree(test_dir)
                    print("✅ 临时文件已清理。")
                except:
                    pass

            time.sleep(3)  # 给 GPU 一个喘息时间

    print("\n🏁 全面体检结束！如果上方有标 ERROR: 的报错，请根据提示修正；若全为 ✅，则可以启动真实 train.py 挂机！")


if __name__ == '__main__':
    main()