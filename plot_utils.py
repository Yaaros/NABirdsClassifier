import os
import pandas as pd
import matplotlib

matplotlib.use('Agg')  # 强制使用无头模式，防止与 PyQt5 的 GUI 线程冲突
import matplotlib.pyplot as plt


def generate_experiment_charts(exp_path):
    """
    根据给定的实验目录，读取 results.csv 并生成 4 张训练折线图。
    使用面向对象方式 (fig, ax) 保证绝对的线程安全。
    """
    csv_path = os.path.join(exp_path, 'results.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"未找到数据文件: {csv_path}")

    # 1. 读取并清洗数据
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()  # 剔除 YOLO 祖传的前后空格
    epochs = df['epoch'].values

    # 设置论文级中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 2. 内部通用绘图函数 (面向对象)
    def plot_and_save(x, y_dict, title, filename, ylabel=""):
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e']

        for idx, (label, y) in enumerate(y_dict.items()):
            ax.plot(x, y, label=label, color=colors[idx % len(colors)], linewidth=2.5)

        ax.set_title(title, fontsize=15, fontweight='bold', pad=15)
        ax.set_xlabel('训练轮数 (Epoch)', fontsize=12)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=12)

        ax.legend(fontsize=11)
        ax.grid(True, linestyle='--', alpha=0.6)

        fig.tight_layout()
        fig.savefig(os.path.join(exp_path, filename), dpi=150)
        plt.close(fig)  # 必须关闭 fig，释放内存并防止重叠

    # 3. 分发绘制 4 张核心图表 (加入容错机制)
    # Box Loss
    loss_dict = {}
    if 'train/box_loss' in df.columns: loss_dict['Train Box Loss'] = df['train/box_loss']
    if 'val/box_loss' in df.columns: loss_dict['Val Box Loss'] = df['val/box_loss']
    if loss_dict:
        plot_and_save(epochs, loss_dict, '边界框损失 (Box Loss) 曲线', 'gen_box_loss.png', 'Loss')

    # mAP
    map_dict = {}
    if 'metrics/mAP50(B)' in df.columns: map_dict['mAP@0.5'] = df['metrics/mAP50(B)']
    if 'metrics/mAP50-95(B)' in df.columns: map_dict['mAP@0.5-0.95'] = df['metrics/mAP50-95(B)']
    if map_dict:
        plot_and_save(epochs, map_dict, '平均精度 (mAP) 曲线', 'gen_map.png', 'mAP')

    # Precision
    if 'metrics/precision(B)' in df.columns:
        plot_and_save(epochs, {'精确率 (Precision)': df['metrics/precision(B)']}, '精确率 (Precision) 曲线',
                      'gen_precision.png', 'Precision')

    # Recall
    if 'metrics/recall(B)' in df.columns:
        plot_and_save(epochs, {'召回率 (Recall)': df['metrics/recall(B)']}, '召回率 (Recall) 曲线', 'gen_recall.png',
                      'Recall')

    return True