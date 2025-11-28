import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F


class EEGNet(nn.Module):
    def __init__(self, opt):
        super(EEGNet, self).__init__()
        # 第一层：时间卷积
        # 使用padding保持尺寸
        self.bn1 = nn.BatchNorm2d(16)

        # 第二层：空间卷积（Depthwise Convolution）
        self.conv2 = nn.Conv2d(16, 32, kernel_size=(8, 1), groups=16)  # Depthwise卷积
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.AvgPool2d(kernel_size=(1, 4))

        # 第三层：逐点卷积（Pointwise Convolution）
        self.conv3 = nn.Conv2d(32, 32, kernel_size=(1, 1))
        self.bn3 = nn.BatchNorm2d(32)
        self.pool3 = nn.AvgPool2d(kernel_size=(1, 8))

        # 全连接层
        self.fc1 = nn.Linear(32, opt.n)  # 根据前面层的输出尺寸调整

    def forward(self, x):
        # 第一层：时间卷积
        x = F.elu(self.conv1(x))
        x = self.bn1(x)
        x = F.dropout(x, p=0.25, training=self.training)

        # 第二层：空间卷积
        x = F.elu(self.conv2(x))
        x = self.bn2(x)
        x = self.pool2(x)
        x = F.dropout(x, p=0.25, training=self.training)

        # 第三层：逐点卷积
        x = F.elu(self.conv3(x))
        x = self.bn3(x)
        x = self.pool3(x)
        x = F.dropout(x, p=0.25, training=self.training)

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = F.elu(self.fc1(x))
        return x
