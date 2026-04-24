import os
import glob
import pandas as pd


def extract_best_metrics():
    base_dir = r"runs/detect"

    # 你的8个实验文件夹关键字
    experiments = [
        "nabirds_yolov8s_exp12",  # 原生
        "nabirds_yolov8s_cbam",  # CBAM
        "nabirds_yolov8s_adown_exp",  # ADown (注意避开ls和aug)
        "nabirds_yolov8s_adown_ls_exp",  # ADown + LS
        "nabirds_yolov8s_adown_ls_aug",  # ADown + LS + Aug
        "nabirds_yolov8s_native_ls_exp",  # 原生 + LS
        "nabirds_yolov8s_native_aug",  # 原生 + Aug
        "nabirds_yolov8s_native_ls_aug"  # 原生 + LS + Aug
    ]

    print(
        f"{'实验名称':<35} | {'Max P(精确率)':<15} | {'Max R(召回率)':<15} | {'Max mAP@0.5':<15} | {'Max mAP@0.5:0.95'}")
    print("-" * 105)

    for prefix in experiments:
        search_pattern = os.path.join(base_dir, f"*{prefix}*", "results.csv")
        files = glob.glob(search_pattern)
        if not files:
            continue

        # 取最新的一个结果
        files.sort(key=os.path.getmtime, reverse=True)
        csv_path = files[0]

        try:
            df = pd.read_csv(csv_path)
            df.columns = df.columns.str.strip()  # 清理空格

            # 提取各项的最大值 (转换为百分比形式，保留1位小数)
            max_p = df['metrics/precision(B)'].max() * 100
            max_r = df['metrics/recall(B)'].max() * 100
            max_m50 = df['metrics/mAP50(B)'].max() * 100
            max_m95 = df['metrics/mAP50-95(B)'].max() * 100

            # 提取简短的实验名用于显示
            exp_name = os.path.basename(os.path.dirname(csv_path))

            print(f"{exp_name:<35} | {max_p:>13.1f}% | {max_r:>13.1f}% | {max_m50:>13.1f}% | {max_m95:>13.1f}%")

        except Exception as e:
            print(f"读取 {prefix} 失败: {e}")


if __name__ == '__main__':
    extract_best_metrics()