import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from torch.nn import TransformerEncoderLayer


# 定义模型
# 模型的输入尺寸为（batch_size,hight,features）
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1600):
        super(PositionalEncoding, self).__init__()
        self.encoding = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(np.log(10000.0) / d_model))
        self.encoding[:, 0::2] = torch.sin(position * div_term)
        self.encoding[:, 1::2] = torch.cos(position * div_term)
        self.encoding = self.encoding.unsqueeze(0)

    def forward(self, x):
        return x + self.encoding[:, :x.size(1), :].to(x.device)


class CNNTransformerModel(nn.Module):
    def __init__(self, opt):
        super(CNNTransformerModel, self).__init__()
        # 定义CNN一些参数
        input_feature = 1
        heights = 1
        conv1 = 16
        conv2 = 32
        d_model = 128  # 设置Transformer模型特征向量的维度
        nhead = 8  # 注意力机制的头数，即将d_model分成多少组来并行计算自注意力，这个数必须能被d_model整除。
        num_layers = 3  # 定义transformer的层数
        kernel_size = 5
        padding = 3
        stride = 1
        self.conv1 = nn.Conv2d(1, 16, (1, 5), 1, 3)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2))
        self.conv2 = nn.Conv2d(16, 32, (1, 5), 1, 3)
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2))
        self.line1 = nn.Linear(8960, 4096)
        self.line2 = nn.Linear(4096, 128)

        # 计算经过卷积之后的width尺寸（batch，height,width）
        width1 = int((input_feature + 2 * padding - kernel_size) / stride + 1)
        width2 = int((width1 + 2 * padding - kernel_size) / stride + 1)
        self.encoder = nn.Linear(conv2 * width2, d_model)# 线性层要与CNN的输出尺寸对应上
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*4,
                                                   dropout=opt.drop_rate, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decoder = nn.Linear(d_model, opt.n)

    def forward(self, x):
        # x = x.unsqueeze(1)  # 增加通道维度
        x = self.conv1(x)
        x = torch.relu(x)
        x = self.pool1(x)
        x = F.dropout(x, p=0.1, training=self.training)
        x = self.conv2(x)
        x = torch.relu(x)
        x = self.pool2(x)
        x = x.view(x.size(0), -1)
        x = self.line1(x)
        x = self.line2(x)
        x = x.unsqueeze(1)  # 修改维度以适应Transformer
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)  # 还原维度
        x = self.decoder(x)
        return x
