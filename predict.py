from ultralytics import YOLO


def main():
    print("正在加载我们自己训练的 NABirds 大模型...")
    # 加载你刚刚从云端下载回来的 best.pt
    model = YOLO('best.pt')

    print("开始进行图像识别...")
    # 对本地图片进行预测
    # show=True 会弹出一个窗口直接展示画好边界框和类别置信度的结果
    # save=True 会把画好框的图片保存到 runs/detect/predict/ 目录下
    results = model.predict(source='test_bird2.jpg', show=True, save=True)

    print("识别完成！")


if __name__ == '__main__':
    main()