import torch
import numpy as np
import torch.nn as nn


# 定义CNN模型
class CNN(nn.Module):
    def __init__(self, opt):
        super(CNN, self).__init__()
        # 第一个卷积层
        self.conv1 = nn.Conv2d(1, 32, kernel_size=(3, 3), stride=1, padding=1)
        # 第二个卷积层
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), stride=1, padding=1)
        # 池化层
        self.pool = nn.MaxPool2d(kernel_size=(2, 2), stride=2, padding=0)
        # 全连接层
        self.fc1 = nn.Linear(64 * 2 * 13, 128)  # 根据卷积层输出调整
        self.fc2 = nn.Linear(128, opt.n)
        # 激活函数和Dropout
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        # print(np.shape(x))
        # Flatten the tensor
        x = x.view(x.size(0), -1)

        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
