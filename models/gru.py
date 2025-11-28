import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np


# 定义 GRU 模型
class GRUClassifier(nn.Module):
    def __init__(self, opt):
        super(GRUClassifier, self).__init__()
        self.hidden_dim = opt.hidden_dim
        self.num_layers = opt.lstm_layers


        # 定义 GRU 层
        self.gru = nn.GRU(opt.c, opt.hidden_dim, opt.lstm_layers, batch_first=True, dropout=opt.drop_rate)

        # 定义输出层
        self.fc = nn.Linear(opt.hidden_dim, opt.n)

        # 定义激活函数
        self.relu = nn.ReLU()

    def forward(self, x):
        # 初始化隐藏状态
        x = x.view(x.size(0), x.size(3), x.size(2))
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)

        # 前向传播 GRU
        out, hn = self.gru(x, h0)

        # 取最后一个时间步的输出
        out = self.fc(self.relu(out[:, -1, :]))
        return out
