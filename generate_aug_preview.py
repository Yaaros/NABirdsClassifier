import os
import cv2
import glob
import numpy as np
import matplotlib.pyplot as plt


def apply_scale_crop(img, scale_factor=1.5):
    """模拟 Scale 增强 (放大并中心裁剪回原图大小)"""
    h, w = img.shape[:2]
    # 放大
    resized = cv2.resize(img, (int(w * scale_factor), int(h * scale_factor)))
    # 计算裁剪边界
    center_y, center_x = resized.shape[0] // 2, resized.shape[1] // 2
    crop_y1 = max(0, center_y - h // 2)
    crop_y2 = crop_y1 + h
    crop_x1 = max(0, center_x - w // 2)
    crop_x2 = crop_x1 + w
    return resized[crop_y1:crop_y2, crop_x1:crop_x2]


def apply_color_flip(img):
    """模拟色彩抖动与水平翻转"""
    # 水平翻转
    img_flipped = cv2.flip(img, 1)
    # 色彩抖动 (转 HSV 提升饱和度和亮度)
    hsv = cv2.cvtColor(img_flipped, cv2.COLOR_RGB2HSV)
    hsv = np.array(hsv, dtype=np.float64)
    hsv[:, :, 1] = hsv[:, :, 1] * 1.3  # 饱和度 x 1.3
    hsv[:, :, 2] = hsv[:, :, 2] * 1.2  # 亮度 x 1.2
    hsv[:, :, 1][hsv[:, :, 1] > 255] = 255
    hsv[:, :, 2][hsv[:, :, 2] > 255] = 255
    hsv = np.array(hsv, dtype=np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def apply_mixup(img1, img2, alpha=0.6):
    """模拟 Mixup 增强"""
    # 保证尺寸一致才能 Mixup
    img2_resized = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    return cv2.addWeighted(img1, alpha, img2_resized, 1 - alpha, 0)


def main():
    test_dir = "./test"
    jpg_files = glob.glob(os.path.join(test_dir, "*.jpg"))

    if len(jpg_files) < 2:
        print("ERROR:./test/ 目录下至少需要 2 张 .jpg 图片来演示 Mixup！")
        return

    # 读取前两张图片并转为 RGB (matplotlib 显示需要 RGB)
    img1 = cv2.cvtColor(cv2.imread(jpg_files[0]), cv2.COLOR_BGR2RGB)
    img2 = cv2.cvtColor(cv2.imread(jpg_files[1]), cv2.COLOR_BGR2RGB)

    # 制作增强效果
    aug_scale = apply_scale_crop(img1, scale_factor=1.4)
    aug_color = apply_color_flip(img1)
    aug_mixup = apply_mixup(img1, img2, alpha=0.7)

    # ================= 绘制 2x2 拼图 =================
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=300)

    axes[0, 0].imshow(img1)
    axes[0, 0].set_title("原始图像 (Original)", fontsize=14, pad=10)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(aug_scale)
    axes[0, 1].set_title("多尺度缩放裁剪 (Scale & Crop)", fontsize=14, pad=10)
    axes[0, 1].axis('off')

    axes[1, 0].imshow(aug_color)
    axes[1, 0].set_title("色彩抖动与翻转 (Color Jitter & Flip)", fontsize=14, pad=10)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(aug_mixup)
    axes[1, 1].set_title("图像混合增强 (Mixup)", fontsize=14, pad=10)
    axes[1, 1].axis('off')

    plt.tight_layout()
    os.makedirs("resources/charts", exist_ok=True)
    save_path = "resources/charts/fig6_aug_preview.png"
    plt.savefig(save_path)
    print(f"🎉 图像增强预览拼图已成功生成并保存至: {save_path}")

    plt.show()


if __name__ == "__main__":
    main()