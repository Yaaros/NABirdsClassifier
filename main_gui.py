import os
import sys
import json
import datetime
import cv2
import csv
import torch
import torch.nn as nn
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QPushButton, QScrollArea,
                             QFrame, QTabWidget, QListWidget, QListWidgetItem,
                             QMessageBox, QComboBox, QGridLayout, QTableWidget,
                             QTableWidgetItem, QHeaderView, QSizePolicy)
from PyQt5.QtCore import Qt, pyqtSignal, QThread
from PyQt5.QtGui import QPixmap, QImage, QFont, QColor, QIcon
from ultralytics import YOLO
import traceback

# 导入分离的画图引擎
try:
    from plot_utils import generate_experiment_charts
except ImportError:
    # 回退方案
    def generate_experiment_charts(exp_path):
        pass


# ==============================================================================
# CBAM 注意力机制动态注入区域 (保留)
# ==============================================================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.f1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu = nn.ReLU()
        self.f2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return x * self.sigmoid(
            self.f2(self.relu(self.f1(self.avg_pool(x)))) + self.f2(self.relu(self.f1(self.max_pool(x)))))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=3 if kernel_size == 7 else 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return x * self.sigmoid(
            self.conv1(torch.cat([torch.mean(x, dim=1, keepdim=True), torch.max(x, dim=1, keepdim=True)[0]], dim=1)))


class CBAM(nn.Module):
    def __init__(self, c1, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(c1, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.sa(self.ca(x))


import ultralytics.nn.tasks as tasks

CBAM.__module__ = 'ultralytics.nn.tasks'
tasks.CBAM = CBAM


# ================= 辅助工具类 =================
def cvimg_to_qpixmap(cv_img):
    rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb_image.shape
    return QPixmap.fromImage(QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888))


def get_dir_size(path):
    try:
        total_size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fn in os.walk(path) for f in fn if
                         not os.path.islink(os.path.join(dp, f)))
        for unit in ['B', 'KB', 'MB', 'GB']:
            if total_size < 1024.0: return f"{total_size:.1f} {unit}"
            total_size /= 1024.0
        return f"{total_size:.1f} TB"
    except Exception:
        return "Unknown"


# 🌟 自适应图片缩放组件
class ScalableImageLabel(QLabel):
    def __init__(self, text=""):
        super().__init__(text)
        self.setAlignment(Qt.AlignCenter)
        self._pixmap = None
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored) # 防止无限放大
        self.setMinimumSize(200, 200)  # 给个最小尺寸，防止界面极度缩小时报错
    def set_pixmap_custom(self, pixmap):
        self._pixmap = pixmap
        self.update_pixmap()

    def resizeEvent(self, event):
        self.update_pixmap()
        super().resizeEvent(event)

    def update_pixmap(self):
        if self._pixmap and not self.size().isEmpty():
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class DropLabel(ScalableImageLabel):
    image_dropped = pyqtSignal(str)

    def __init__(self, title):
        super().__init__(title)
        self.setStyleSheet(
            "QLabel { border: 2px dashed #aaa; border-radius: 10px; background-color: #f9f9f9; color: #666; font-size: 11pt; }")
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls and urls[0].toLocalFile().lower().endswith(('.png', '.jpg', '.jpeg')):
            self.image_dropped.emit(urls[0].toLocalFile())


# ================= 后台安全绘图线程 =================
class PlotWorker(QThread):
    finished_signal = pyqtSignal()
    error_signal = pyqtSignal(str)

    def __init__(self, exp_path):
        super().__init__()
        self.exp_path = exp_path

    def run(self):
        try:
            generate_experiment_charts(self.exp_path)
            self.finished_signal.emit()
        except Exception as e:
            self.error_signal.emit(str(e))


# ================= 动态自适应实验卡片 =================
class ExpCard(QFrame):
    def __init__(self, exp_name, exp_path, is_best, is_native, click_callback):
        super().__init__()
        self.exp_path = exp_path
        self.click_callback = click_callback

        if is_best:
            border_color, bg_hover, title_suffix = "#e74c3c", "#fdf2e9", " 🏆(最佳)"
        elif is_native:
            border_color, bg_hover, title_suffix = "#f39c12", "#fcf3cf", " ⚡️(原生)"
        else:
            border_color, bg_hover, title_suffix = "#3498db", "#f0f8ff", ""

        self.setStyleSheet(
            f"ExpCard {{ border: 2px solid {border_color}; border-radius: 12px; background-color: #ffffff; }} ExpCard:hover {{ background-color: {bg_hover}; }}")
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        layout = QVBoxLayout()
        self.title_label = QLabel(exp_name + title_suffix)
        self.title_label.setWordWrap(True)
        self.title_label.setStyleSheet("color: black; font-weight: bold; font-size: 14pt; border: none;")

        info_label_text = f"最后修改: {datetime.datetime.fromtimestamp(os.path.getmtime(exp_path)).strftime('%Y-%m-%d %H:%M')}\n大小: {get_dir_size(exp_path)}"
        self.info_label = QLabel(info_label_text)
        self.info_label.setStyleSheet("color: gray; font-size: 10pt; border: none;")

        layout.addWidget(self.title_label)
        layout.addWidget(self.info_label)
        layout.addStretch()
        self.setLayout(layout)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            raw_title = self.title_label.text().split(" 🏆")[0].split(" ⚡️")[0]
            self.click_callback(self.exp_path, raw_title)


# ================= 全局中央预测台 =================
class GlobalPredictWindow(QWidget):
    def __init__(self, exp_folders, base_dir, return_callback):
        super().__init__()
        self.exp_folders, self.base_dir, self.return_callback = exp_folders, base_dir, return_callback
        self.model = None
        self.current_model_path = ""
        self.translate_dict = {}
        if os.path.exists('translate.json'):
            try:
                with open('translate.json', 'r', encoding='utf-8') as f:
                    self.translate_dict = json.load(f)
            except:
                pass
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        top_layout = QHBoxLayout()
        back_btn = QPushButton("⬅ 返回首页")
        back_btn.setStyleSheet("font-size: 12pt; padding: 10px;")
        back_btn.clicked.connect(self.return_callback)
        top_layout.addWidget(back_btn)
        top_layout.addWidget(QLabel("中央全局预测台").setFont(QFont("Microsoft YaHei", 16, QFont.Bold)))
        top_layout.addStretch()
        layout.addLayout(top_layout)

        main_split = QHBoxLayout()

        # 左侧模型选择面板
        left_panel = QVBoxLayout()
        left_panel.addWidget(QLabel("1. 请选择要调用的实验模型:").setFont(QFont("Microsoft YaHei", 12)))
        self.model_list = QListWidget()
        self.model_list.setFixedWidth(300)
        self.model_list.setFont(QFont("Microsoft YaHei", 10))
        self.model_list.addItems(self.exp_folders)
        left_panel.addWidget(self.model_list)
        main_split.addLayout(left_panel)

        right_panel = QVBoxLayout()
        ctrl_layout = QHBoxLayout()
        self.resource_combo = QComboBox()
        self.resource_combo.addItem("-- 2. 请选择 resources/predict 下的图片 --")
        self.resource_combo.setFont(QFont("Microsoft YaHei", 10))
        os.makedirs('resources/predict', exist_ok=True)
        try:
            for f in os.listdir('resources/predict'):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')): self.resource_combo.addItem(f)
        except Exception:
            pass
        self.resource_combo.currentIndexChanged.connect(self.on_combo_select)

        # 3. 预测按钮样式 (去除了火箭符号，居中排布)
        self.btn_predict = QPushButton("开始预测")
        self.btn_predict.setFixedHeight(50)
        self.btn_predict.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.btn_predict.setStyleSheet(
            "background-color: #e67e22; color: white; font-weight: bold; border-radius: 5px; font-size: 14pt; padding: 5px 20px;")
        self.btn_predict.clicked.connect(self.run_prediction)

        # 数字 4 和 1 代表宽度分配比例，让下拉框占 4 份，按钮占 1 份
        ctrl_layout.addWidget(self.resource_combo, 4)
        ctrl_layout.addWidget(self.btn_predict, 1)

        self.drop_area = DropLabel("拖拽图片到此区域 (可选) \n或使用上方下拉菜单选择")
        self.drop_area.image_dropped.connect(self.load_image_for_predict)

        self.result_info = QLabel("等待预测...")
        self.result_info.setFont(QFont("Microsoft YaHei", 12))
        self.result_info.setStyleSheet("color: #333; padding: 10px;")

        self.current_pred_img_path = None
        right_panel.addLayout(ctrl_layout)
        right_panel.addWidget(self.drop_area, stretch=1)
        right_panel.addWidget(self.result_info)

        main_split.addLayout(right_panel, stretch=1)
        layout.addLayout(main_split)
        self.setLayout(layout)

    def on_combo_select(self, index):
        if index > 0: self.load_image_for_predict(os.path.join('resources/predict', self.resource_combo.currentText()))

    def load_image_for_predict(self, filepath):
        self.current_pred_img_path = filepath
        self.drop_area.set_pixmap_custom(QPixmap(filepath))
        self.result_info.setText(f"❓ 已加载图片: {os.path.basename(filepath)}")

    def run_prediction(self):
        if not self.current_pred_img_path: return QMessageBox.warning(self, "警告", "请选择一张图片！")
        selected_model = self.model_list.currentItem()
        if not selected_model: return QMessageBox.warning(self, "警告", "请在左侧选择一个实验模型！")

        weights_path = os.path.join(self.base_dir, selected_model.text(), 'weights', 'best.pt')
        if not os.path.exists(weights_path): return QMessageBox.critical(self, "错误", "未找到 best.pt！")

        self.result_info.setText("⏳ 模型疯狂推理中...")
        QApplication.processEvents()

        try:
            if self.current_model_path != weights_path:
                self.model = YOLO(weights_path)
                self.current_model_path = weights_path
            res = self.model(self.current_pred_img_path)[0]
            if len(res.boxes) > 0:
                top_box = res.boxes[0]
                eng_name = self.model.names[int(top_box.cls[0].item())]
                zh_name = self.translate_dict.get(eng_name, eng_name)
                self.result_info.setText(
                    f"✅ 识别成功！\n结果: {zh_name} ({eng_name}) | 置信度: {top_box.conf[0].item() * 100:.2f}%")
            else:
                self.result_info.setText("ERROR: 未检测到鸟类。")
            self.drop_area.set_pixmap_custom(cvimg_to_qpixmap(res.plot()))
        except Exception as e:
            QMessageBox.critical(self, "推理错误", str(e))


# ================= 详情窗口 =================
class DetailWindow(QWidget):
    def __init__(self, exp_name, exp_path, return_callback):
        super().__init__()
        self.exp_name, self.exp_path, self.return_callback = exp_name, exp_path, return_callback
        self.model = None
        self.translate_dict = {}
        if os.path.exists('translate.json'):
            try:
                with open('translate.json', 'r', encoding='utf-8') as f:
                    self.translate_dict = json.load(f)
            except:
                pass
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        top_layout = QHBoxLayout()
        back_btn = QPushButton("⬅ 返回首页")
        back_btn.setStyleSheet("font-size: 12pt; padding: 10px;")
        back_btn.clicked.connect(self.return_callback)
        top_layout.addWidget(back_btn)
        top_layout.addWidget(QLabel(f"当前实验: {self.exp_name}").setFont(QFont("Microsoft YaHei", 16, QFont.Bold)))
        top_layout.addStretch()
        layout.addLayout(top_layout)

        self.tabs = QTabWidget()
        self.tab_predict = QWidget()
        self.tab_charts = QWidget()

        self.tabs.addTab(self.tab_predict, "🦅 预测图片")
        self.tabs.addTab(self.tab_charts, "📊 训练图表展示")

        self.init_predict_tab()
        self.init_charts_tab()

        layout.addWidget(self.tabs)
        self.setLayout(layout)

    def init_predict_tab(self):
        # 完整保留了代码1的上方选择图片和预测按钮布局
        layout = QVBoxLayout()
        ctrl_layout = QHBoxLayout()
        self.resource_combo = QComboBox()
        self.resource_combo.addItem("-- 请选择 resources/predict 下的图片 --")
        self.resource_combo.setFont(QFont("Microsoft YaHei", 10))
        os.makedirs('resources/predict', exist_ok=True)
        try:
            for f in os.listdir('resources/predict'):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')): self.resource_combo.addItem(f)
        except Exception:
            pass

        self.resource_combo.currentIndexChanged.connect(self.on_combo_select)

        # 开始预测按钮样式
        self.btn_predict = QPushButton("开始预测")
        self.btn_predict.setFixedHeight(50)
        self.btn_predict.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.btn_predict.setStyleSheet(
            "background-color: #2ecc71; color: white; font-weight: bold; border-radius: 5px; font-size: 14pt; padding: 5px 20px;")
        self.btn_predict.clicked.connect(self.run_prediction)

        ctrl_layout.addWidget(self.resource_combo, 4)
        ctrl_layout.addWidget(self.btn_predict, 1)

        self.drop_area = DropLabel("拖拽图片到此区域 (可选) \n或使用上方下拉菜单选择")
        self.drop_area.image_dropped.connect(self.load_image_for_predict)

        self.result_info = QLabel("等待预测...")
        self.result_info.setFont(QFont("Microsoft YaHei", 12))

        self.current_pred_img_path = None
        layout.addLayout(ctrl_layout)
        layout.addWidget(self.drop_area, stretch=1)
        layout.addWidget(self.result_info)
        self.tab_predict.setLayout(layout)

    def on_combo_select(self, index):
        if index > 0: self.load_image_for_predict(os.path.join('resources/predict', self.resource_combo.currentText()))

    def load_image_for_predict(self, filepath):
        self.current_pred_img_path = filepath
        self.drop_area.set_pixmap_custom(QPixmap(filepath))
        self.result_info.setText(f"❓ 已加载: {os.path.basename(filepath)}")

    def run_prediction(self):
        if not self.current_pred_img_path: return QMessageBox.warning(self, "警告", "请选择图片！")
        weights_path = os.path.join(self.exp_path, 'weights', 'best.pt')
        if not os.path.exists(weights_path): return QMessageBox.critical(self, "错误", "找不到 best.pt！")

        self.result_info.setText("⏳ 模型推理中...")
        QApplication.processEvents()
        try:
            if self.model is None: self.model = YOLO(weights_path)
            res = self.model(self.current_pred_img_path)[0]
            if len(res.boxes) > 0:
                top_box = res.boxes[0]
                eng_name = self.model.names[int(top_box.cls[0].item())]
                zh_name = self.translate_dict.get(eng_name, eng_name)
                self.result_info.setText(
                    f"✅ 预测成功！\n结果: {zh_name} ({eng_name}) | 置信度: {top_box.conf[0].item() * 100:.2f}%")
            else:
                self.result_info.setText("ERROR: 未检测到鸟类。")
            self.drop_area.set_pixmap_custom(cvimg_to_qpixmap(res.plot()))
        except Exception as e:
            QMessageBox.critical(self, "推理错误", str(e))

    def init_charts_tab(self):
        self.chart_layout = QHBoxLayout()
        self.img_list = QListWidget()
        self.img_list.setFixedWidth(200)
        self.img_list.setFont(QFont("Microsoft YaHei", 10))
        self.img_list.itemClicked.connect(
            lambda item: self.chart_display.set_pixmap_custom(QPixmap(os.path.join(self.exp_path, item.text()))))

        self.chart_display = ScalableImageLabel("请在左侧选择要查看的图表")
        self.chart_display.setStyleSheet("background-color: #eee;")

        self.right_panel = QVBoxLayout()
        self.right_panel.addWidget(self.chart_display, stretch=1)

        self.gen_btn = QPushButton("🔄 当前无图表，点击生成训练图表")
        self.gen_btn.setStyleSheet(
            "background-color: #27ae60; color: white; font-weight: bold; font-size: 14pt; padding: 10px;")
        self.gen_btn.clicked.connect(self.generate_charts)
        self.gen_btn.hide()
        self.right_panel.addWidget(self.gen_btn)

        self.chart_layout.addWidget(self.img_list)
        self.chart_layout.addLayout(self.right_panel, stretch=1)
        self.tab_charts.setLayout(self.chart_layout)
        self.load_images_list()

    def load_images_list(self):
        self.img_list.clear()
        try:
            imgs = [f for f in os.listdir(self.exp_path) if f.lower().startswith('gen_') and f.lower().endswith('.png')]
        except Exception:
            imgs = []

        if not imgs:
            self.chart_display.setText("⚠️ 未找到图表\n若无图片请点击下方按钮等待生成")
            self.gen_btn.show()
        else:
            self.img_list.addItems(imgs)
            self.gen_btn.hide()

    def generate_charts(self):
        self.gen_btn.setText("⏳ 安全绘图中，请稍候...")
        self.gen_btn.setEnabled(False)
        self.worker = PlotWorker(self.exp_path)
        self.worker.finished_signal.connect(self.on_plot_finished)
        self.worker.error_signal.connect(
            lambda msg: QMessageBox.critical(self, "绘图失败", msg) or self.gen_btn.setEnabled(True))
        self.worker.start()

    def on_plot_finished(self):
        QMessageBox.information(self, "成功", "图表生成完毕！")
        self.load_images_list()


# ================= Compare Window =================
class CompareWindow(QWidget):
    def __init__(self, base_dir, return_callback):
        super().__init__()
        self.base_dir, self.return_callback = base_dir, return_callback
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        top_layout = QHBoxLayout()
        back_btn = QPushButton("⬅ 返回首页")
        back_btn.setStyleSheet("font-size: 12pt; padding: 10px;")
        back_btn.clicked.connect(self.return_callback)
        top_layout.addWidget(back_btn)
        top_layout.addWidget(QLabel("📊 多模型性能横向对比").setFont(QFont("Microsoft YaHei", 16, QFont.Bold)))
        top_layout.addStretch()
        layout.addLayout(top_layout)

        self.tabs = QTabWidget()
        self.tab_trend, self.tab_bar, self.tab_table = QWidget(), QWidget(), QWidget()
        self.tabs.addTab(self.tab_trend, "📈 训练趋势对比图")
        self.tabs.addTab(self.tab_bar, "🏆 峰值精度直方图")
        self.tabs.addTab(self.tab_table, "📋 详细数据表格")

        self.init_image_tab(self.tab_trend, 'resources/charts/paper_fig1_smoothed_trend.png')
        self.init_image_tab(self.tab_bar, 'resources/charts/paper_fig2_max_map_bar.png')

        table_layout = QVBoxLayout()
        self.table = QTableWidget()
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels(
            ["实验名称", "最佳 mAP50", "最佳 mAP50-95", "精准率(P)", "召回率(R)", "权重(MB)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table_layout.addWidget(self.table)
        self.tab_table.setLayout(table_layout)
        self.load_table()

        layout.addWidget(self.tabs)
        self.setLayout(layout)

    def init_image_tab(self, tab, img_path):
        layout = QVBoxLayout()
        img_label = ScalableImageLabel()
        if os.path.exists(img_path):
            img_label.set_pixmap_custom(QPixmap(img_path))
        else:
            img_label.setText(f"未找到高清对比图，请先运行绘图脚本！\n缺少路径: {img_path}")
        layout.addWidget(img_label)
        tab.setLayout(layout)

    def load_table(self):
        if not os.path.exists(self.base_dir): return
        exp_folders = [f for f in os.listdir(self.base_dir) if os.path.isdir(os.path.join(self.base_dir, f))]
        self.table.setRowCount(len(exp_folders))
        for row, exp_name in enumerate(exp_folders):
            items = [exp_name, "N/A", "N/A", "N/A", "N/A", "N/A"]
            try:
                pt_path = os.path.join(self.base_dir, exp_name, 'weights', 'best.pt')
                if os.path.exists(pt_path):
                    items[-1] = f"{os.path.getsize(pt_path) / (1024 ** 2):.2f} MB"

                with open(os.path.join(self.base_dir, exp_name, 'results.csv'), 'r') as f:
                    r = csv.reader(f)
                    h = [x.strip() for x in next(r)]
                    im, ip, ir = h.index('metrics/mAP50(B)'), h.index('metrics/precision(B)'), h.index(
                        'metrics/recall(B)')
                    max_map = 0.0
                    for line in r:
                        if float(line[im].strip()) > max_map:
                            max_map = float(line[im].strip())
                            items[1:5] = [line[im].strip(), line[h.index('metrics/mAP50-95(B)')].strip(),
                                          line[ip].strip(), line[ir].strip()]
            except Exception:
                pass
            for col, text in enumerate(items):
                i = QTableWidgetItem(text)
                i.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, col, i)


# ================= MainWindow =================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NABirds 细粒度检测系统 (YOLOv8 消融评估终端)")
        self.resize(1200, 800)
        icon_path = 'resources/icon.png'
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        else:
            print(f"Warning: App icon not found at {icon_path}")
        self.init_home()

    def init_home(self):
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        layout = QVBoxLayout()

        top_bar = QHBoxLayout()
        self.title_label = QLabel("📁 模型仓库与综合性能评估面板")
        self.title_label.setFont(QFont("Microsoft YaHei", 18, QFont.Bold))
        self.btn_compare = QPushButton("📊 启动对比大厅")
        self.btn_compare.setFixedHeight(50)
        self.btn_compare.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.btn_compare.setStyleSheet(
            "background-color: #9b59b6; color: white; font-weight: bold; border-radius: 8px; font-size: 14pt; padding-left: 20px; padding-right: 20px;")
        self.btn_compare.clicked.connect(self.open_compare)
        top_bar.addWidget(self.title_label);
        top_bar.addStretch();
        top_bar.addWidget(self.btn_compare)
        layout.addLayout(top_bar)

        self.grid_widget = QWidget()
        self.grid_layout = QGridLayout()
        self.grid_layout.setSpacing(15)
        self.grid_widget.setLayout(self.grid_layout)
        layout.addWidget(self.grid_widget, stretch=1)

        self.central_widget.setLayout(layout)
        self.load_experiments()

    def load_experiments(self):
        base_dir = 'runs/detect'
        if not os.path.exists(base_dir): return
        exp_folders = sorted([f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))],
                             reverse=True)

        global_max_map, best_exp_name = 0.0, ""
        for exp in exp_folders:
            try:
                with open(os.path.join(base_dir, exp, 'results.csv'), 'r') as f:
                    csv_reader = csv.reader(f)
                    h = [x.strip() for x in next(csv_reader)]
                    m50_idx = h.index('metrics/mAP50(B)')
                    val = max([float(line[m50_idx].strip()) for line in csv_reader if len(line) > m50_idx])
                    if val > global_max_map: global_max_map, best_exp_name = val, exp
            except:
                pass

        # 引入代码2的环绕九宫格逻辑，最多展示8个实验在周边
        positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)]

        for i, exp in enumerate(exp_folders[:8]):
            card = ExpCard(exp, os.path.join(base_dir, exp), exp == best_exp_name, "exp12" in exp, self.open_detail)
            r, c = positions[i]
            self.grid_layout.addWidget(card, r, c)

        # 把代码2的中央预测舱加回去，霸占中央(1, 1)位置，同时按要求去除了靶子符号
        center_btn = QPushButton("\n中央预测台\n")
        center_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        center_btn.setStyleSheet(
            "background-color: #2c3e50; color: white; font-size: 18pt; font-weight: bold; border-radius: 15px; border: 3px dashed #f39c12;")
        center_btn.clicked.connect(
            lambda: self.setCentralWidget(GlobalPredictWindow(exp_folders, base_dir, self.return_home)))
        self.grid_layout.addWidget(center_btn, 1, 1)

    # Key监听：全屏沉浸 F11
    def keyPressEvent(self, event):
        if event.key() == Qt.Key_F11:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
        elif event.key() == Qt.Key_Escape and self.isFullScreen():
            self.showNormal()

    def open_detail(self, exp_path, exp_name):
        self.setCentralWidget(DetailWindow(exp_name, exp_path, self.return_home))

    def open_compare(self):
        self.setCentralWidget(CompareWindow('runs/detect', self.return_home))

    def return_home(self):
        self.init_home()


# ================= Global Exception Handler =================
def global_exception_handler(exc_type, exc_value, exc_traceback):
    traceback.print_exception(exc_type, exc_value, exc_traceback)
    msg_box = QMessageBox()
    msg_box.setIcon(QMessageBox.Critical)
    msg_box.setWindowTitle("程序崩溃")
    msg_box.setText(f"错误：{exc_value}")
    msg_box.setDetailedText("".join(traceback.format_exception(exc_type, exc_value, exc_traceback)))
    msg_box.exec_()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    icon_path = 'resources/icon.png'
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))
    sys.excepthook = global_exception_handler
    app.setFont(QFont("Microsoft YaHei", 10))
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())