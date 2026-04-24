import torch
import torch.nn as nn
import ultralytics.nn.tasks as tasks

# ================= CBAM 模块 =================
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
        avg_out = self.f2(self.relu(self.f1(self.avg_pool(x))))
        max_out = self.f2(self.relu(self.f1(self.max_pool(x))))
        return x * self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return x * self.sigmoid(self.conv1(torch.cat([avg_out, max_out], dim=1)))

class CBAM(nn.Module):
    def __init__(self, c1, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(c1, ratio)
        self.sa = SpatialAttention(kernel_size)
    def forward(self, x):
        return self.sa(self.ca(x))

# # ================= ADown 模块 (YOLOv9 风格) =================
# class ADown(nn.Module):
#     def __init__(self, c1, c2):  # c1: 输入通道, c2: 输出通道
#         super().__init__()
#         self.c = c2 // 2
#         self.avg = nn.AvgPool2d(kernel_size=2, stride=2)
#         self.conv1 = nn.Conv2d(c1 // 2, self.c, 3, 2, 1)
#         self.conv2 = nn.Conv2d(c1 // 2, self.c, 1, 1, 0)
#     def forward(self, x):
#         x = self.avg(x)
#         x1, x2 = x.chunk(2, 1)
#         x1 = self.conv1(x1)
#         x2 = self.conv2(x2)
#         return torch.cat((x1, x2), 1)

# ================= 反射注入逻辑 =================
# 伪装模块来源，防止权重保存/加载时找不到类
CBAM.__module__ = 'ultralytics.nn.tasks'
# ADown.__module__ = 'ultralytics.nn.tasks'

# 注入到官方全局字典
tasks.CBAM = CBAM
# tasks.ADown = ADown

print("自定义算法模块 (CBAM) 已成功注入 Ultralytics 框架。")