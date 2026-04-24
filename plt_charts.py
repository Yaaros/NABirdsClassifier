import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==================== 1. 全局字体与样式设置 ====================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300


def smooth_curve(points, factor=0.75):
    """
    改进的平滑算法：稍微降低 factor 防止初期低分拖拽后期曲线，
    同时跳过早期的 NaN 或 0 值，加速平滑曲线的回升。
    """
    smoothed_points = []
    for point in points:
        if pd.isna(point):
            smoothed_points.append(point)
            continue
        if not smoothed_points or (len(smoothed_points) == 1 and smoothed_points[0] < 0.01):
            smoothed_points.append(point)
        else:
            smoothed_points.append(smoothed_points[-1] * factor + point * (1 - factor))
    return smoothed_points


def get_latest_csv(base_dir, exact_prefix):
    """
    修复后的精确匹配逻辑：不再使用模糊的 *prefix*，而是严格要求文件夹以前缀开头，并以 _exp 结尾。
    """
    # 针对原生基线模型的特判
    if exact_prefix == "nabirds_yolov8s":
        special_path = os.path.join(base_dir, "nabirds_yolov8s_exp12", "results.csv")
        if os.path.exists(special_path): return special_path

    # 精确匹配，例如 "nabirds_yolov8s_adown_exp*" 绝对不会匹配到 "nabirds_yolov8s_adown_ls_exp*"
    search_pattern = os.path.join(base_dir, f"{exact_prefix}_exp*", "results.csv")
    files = glob.glob(search_pattern)

    if not files: return None
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]


def main():
    base_dir = r"runs/detect"
    os.makedirs("resources/charts", exist_ok=True)

    # 修改为严谨的前缀名（与你本地的真实文件夹名严格对应）
    experiment_dict = {
        "原生 (Baseline)": "nabirds_yolov8s",
        "YOLOv8s + CBAM": "nabirds_yolov8s_cbam",
        "YOLOv8s + ADown": "nabirds_yolov8s_adown",
        "YOLOv8s + ADown + LS": "nabirds_yolov8s_adown_ls",
        "YOLOv8s + ADown + LS + Aug": "nabirds_yolov8s_adown_ls_aug",
        "YOLOv8s原生 + LS": "nabirds_yolov8s_native_ls",
        "YOLOv8s原生 + Aug": "nabirds_yolov8s_native_aug",
        "YOLOv8s原生 + LS + Aug": "nabirds_yolov8s_native_ls_aug"
    }

    results_data = {}
    max_map_dict = {}

    print("🔍 正在严格扫描并读取实验数据...")
    for label, prefix in experiment_dict.items():
        csv_path = get_latest_csv(base_dir, prefix)
        if csv_path and os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                df.columns = df.columns.str.strip()
                epochs = df['epoch'].values
                map50_raw = df['metrics/mAP50(B)'].values
                map50_smooth = smooth_curve(map50_raw, factor=0.75)

                results_data[label] = {
                    'epochs': epochs,
                    'map50_smooth': map50_smooth
                }
                max_map_dict[label] = np.max(map50_raw)
                print(f" 成功加载: [{label}] <- {os.path.dirname(csv_path)} (最高 mAP: {max_map_dict[label]:.4f})")
            except Exception as e:
                print(f"⚠️ 解析失败 {label}: {e}")
        else:
            print(f"ERROR: 未找到对应实验目录，跳过: {label}")

    if not results_data:
        print("没有找到任何实验数据，请检查路径！")
        return

    colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']

    # ==================== 图 1：极限放大的平滑折线图 ====================
    plt.figure(figsize=(10, 6))
    for idx, (label, data) in enumerate(results_data.items()):
        plt.plot(data['epochs'], data['map50_smooth'], label=label, color=colors[idx % len(colors)], linewidth=2)

    plt.title("各方案验证集精度 (mAP@0.5) 训练趋势 (经EMA平滑处理)", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("训练轮数 (Epochs)", fontsize=13)
    plt.ylabel("mAP@0.5 (Smoothed)", fontsize=13)

    # 🔥 调整了 X 轴和 Y 轴可视范围，确保 ADown 能露出来
    plt.xlim(20, 100)
    plt.ylim(0.72, 0.86)  # 把下限拉低到了 0.72

    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower right', fontsize=10, framealpha=0.9)
    plt.tight_layout()
    plt.savefig("resources/charts/paper_fig1_smoothed_trend.png")
    print("\n📸 训练趋势图已保存至: resources/charts/paper_fig1_smoothed_trend.png")

    # ==================== 图 2：峰值精度对比条形图 ====================
    plt.figure(figsize=(12, 6))
    sorted_maps = sorted(max_map_dict.items(), key=lambda x: x[1])
    labels = [x[0] for x in sorted_maps]
    values = [x[1] for x in sorted_maps]

    bar_colors = ['#bdc3c7'] * (len(values) - 1) + ['#e74c3c']
    bars = plt.barh(labels, values, color=bar_colors, edgecolor='black', height=0.6)

    plt.title("各模型最终峰值识别精度 (Max mAP@0.5) 横向对比", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("最高 mAP@0.5", fontsize=13)
    plt.xlim(0.72, 0.86)
    plt.grid(axis='x', linestyle='--', alpha=0.6)

    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.002, bar.get_y() + bar.get_height() / 2,
                 f'{width:.4f}', ha='left', va='center', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig("resources/charts/paper_fig2_max_map_bar.png")
    print("📸 条形图已保存至: resources/charts/paper_fig2_max_map_bar.png")
    plt.show()


if __name__ == '__main__':
    main()