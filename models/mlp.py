import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# 定义 MLP 模型
class MLPClassifier(nn.Module):
    def __init__(self, opt):
        super(MLPClassifier, self).__init__()
        self.input_dim = opt.c * opt.f  # 输入维度（假设输入是 (batch_size, 1, h, c)）
        self.hidden_dim = opt.hidden_dim
        self.output_dim = opt.n

        # 定义全连接层
        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc3 = nn.Linear(self.hidden_dim, self.output_dim)

        # 定义激活函数
        self.relu = nn.ReLU()

    def forward(self, x):
        # 将输入数据展平为一维向量
        x = x.view(x.size(0), -1)
        # 第一层全连接
        x = self.relu(self.fc1(x))
        # 第二层全连接
        x = self.relu(self.fc2(x))
        # 输出层
        x = self.fc3(x)
        return x