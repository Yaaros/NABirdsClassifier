import os
import time
import torch
from ultralytics import YOLO

# 缓解显存碎片化问题
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def get_next_exp_name(project_dir, model_name):
    """自动获取下一个可用的实验文件夹名称，例如 nabirds_yolo11s_exp1"""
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
    models_to_train = [
        ("yolov5s", "yolov5s.pt"),  # 老模型
        ("yolov8s", "yolov8s.pt"),  # 已运行
        ("yolo11s", "yolo11s.pt"),  # Ultralytics 最推荐的模型
        ("rtdetr-l", "rtdetr-l.pt")  # 百度的 Vision Transformer 检测器 (RT-DETR官方起步只有 l 版本)
    ]

    # 直接用字符串'runs/detect'会导致路径嵌套
    project_dir = os.path.abspath('../runs/detect')
    report_file = '../benchmark_report.txt'

    # 初始化统计报告文件
    with open(report_file, 'a', encoding='utf-8') as f:
        f.write(f"\n{'=' * 40}\n")
        f.write(f"实验启动时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{'=' * 40}\n")

    for model_alias, weight_file in models_to_train:
        print(f"\n\n🚀 准备启动模型训练: {model_alias.upper()} (权重: {weight_file})")

        # 获取智能累加的文件夹名字
        exp_name = get_next_exp_name(project_dir, model_alias)

        # 加载模型
        model = YOLO(weight_file)

        # Transformer 架构 (RT-DETR) 极其吃显存，建议 batch 调低；普通 YOLO 架构可以保持 32 或 48
        current_batch = 16 if "rtdetr" in model_alias else 48

        # 记录初始状态
        start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # 先清空一下缓存
            torch.cuda.reset_peak_memory_stats()  # 性能指标

        try:
            # 开始训练
            model.train(
                data='yolo_dataset/dataset.yaml',
                epochs=100,
                imgsz=640,
                batch=current_batch,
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

        # 统计性能指标
        end_time = time.time()
        total_hours = (end_time - start_time) / 3600.0
        peak_vram_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)

        # 写入报告
        report_msg = (
            f"模型: {model_alias}\n"
            f"实验目录: {project_dir}/{exp_name}\n"
            f"训练状态: {status}\n"
            f"总耗时: {total_hours:.2f} 小时\n"
            f"显存峰值占用: {peak_vram_gb:.2f} GB\n"
            f"{'-' * 40}\n"
        )
        print(f"\n📊 {model_alias} 性能统计:\n{report_msg}")

        with open(report_file, 'a', encoding='utf-8') as f:
            f.write(report_msg)

        # 清理显存
        del model
        torch.cuda.empty_cache()
        time.sleep(5)  # 确保显存释放

    print("🎉 所有排队的模型均已训练完毕！请查看 benchmark_report.txt 获取性能汇总。")


if __name__ == '__main__':
    main()