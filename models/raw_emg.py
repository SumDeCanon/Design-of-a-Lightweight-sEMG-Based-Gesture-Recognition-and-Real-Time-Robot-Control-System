import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F


class RawEMG(nn.Module):
    def __init__(self, number_of_class, ):
        super(RawEMG, self).__init__()
        # 第一层：时间卷积
        self.conv1 = nn.Conv2d(1, 8, kernel_size=(1, 32), padding=(0, 16))  # 减少通道数和卷积核大小
        self.bn1 = nn.BatchNorm2d(8)

        # 第二层：空间卷积（Depthwise Convolution）
        self.conv2 = nn.Conv2d(8, 16, kernel_size=(4, 1), groups=8)  # 减少通道数和卷积核大小
        self.bn2 = nn.BatchNorm2d(16)
        self.pool2 = nn.AvgPool2d(kernel_size=(1, 2))  # 减少池化核大小

        # 全连接层
        self.fc1 = nn.Linear(2080, number_of_class)  # 根据前面层的输出尺寸调整

    def forward(self, x):
        # 第一层：时间卷积
        x = F.relu(self.conv1(x))  # 使用ReLU激活函数
        x = self.bn1(x)
        x = F.dropout(x, p=0.25, training=self.training)

        # 第二层：空间卷积
        x = F.relu(self.conv2(x))  # 使用ReLU激活函数
        x = self.bn2(x)
        x = self.pool2(x)
        x = F.dropout(x, p=0.25, training=self.training)

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = self.fc1(x)

        return x