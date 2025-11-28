import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGsimnet(nn.Module):
    def __init__(self, opt):
        super(EEGsimnet, self).__init__()
        # 第一层：时间卷积
        self.conv1 = nn.Conv2d(1, 4, kernel_size=(1, 16), padding=(0, 8))  # 减少通道数和卷积核大小
        self.bn1 = nn.BatchNorm2d(4)

        # 第二层：空间卷积（Depthwise Convolution）
        self.conv2 = nn.Conv2d(4, 8, kernel_size=(2, 1), groups=4)  # 减少通道数和卷积核大小
        self.bn2 = nn.BatchNorm2d(8)

        # 全连接层
        self.fc1 = nn.Linear(2968, opt.n)  # 根据前面层的输出尺寸调整

    def forward(self, x):
        # 第一层：时间卷积
        x = F.relu(self.conv1(x))  # 使用ReLU激活函数
        x = self.bn1(x)
        x = F.dropout(x, p=0.25, training=self.training)

        # 第二层：空间卷积
        x = F.relu(self.conv2(x))  # 使用ReLU激活函数
        x = self.bn2(x)
        x = F.dropout(x, p=0.25, training=self.training)

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = self.fc1(x)

        return x

