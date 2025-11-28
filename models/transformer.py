import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoderLayer
import numpy as np


# 定义位置编码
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


# 定义 Transformer 模型
class TransformerModel(nn.Module):
    def __init__(self, opt):
        super(TransformerModel, self).__init__()
        self.input_dim = opt.c  # 输入维度（假设输入是 (batch_size, seq_len, c)）
        self.hidden_dim = opt.transformer_hidden_layers
        self.output_dim = opt.n
        self.seq_len = opt.f  # 序列长度

        input_feature = 1
        padding = 3
        kernel_size = 5
        stride = 1
        d_model = 416  # 设置Transformer模型特征向量的维度
        nhead = 8  # 注意力机制的头数，即将d_model分成多少组来并行计算自注意力，这个数必须能被d_model整除。
        num_layers = 1  # 定义transformer的层数

        # 定义 Transformer 编码器
        # 计算经过卷积之后的width尺寸（batch，height,width）
        width1 = int((input_feature + 2 * padding - kernel_size) / stride + 1)
        width2 = int((width1 + 2 * padding - kernel_size) / stride + 1)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*4,
                                                   dropout=opt.drop_rate, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decoder = nn.Linear(d_model, opt.n)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = x.unsqueeze(1)  # 修改维度以适应Transformer
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)  # 还原维度
        x = self.decoder(x)
        return x
