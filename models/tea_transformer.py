import torch
import torch.nn as nn
import numpy as np


class TeacherTransformer(nn.Module):
    """
    注意：在正式使用的时候，CnnBlk()模块的BN层需要修改成Batchnorm2D()
    """
    def __init__(self, num_fb, c, f, drop_rate, n):
        super(TeacherTransformer, self).__init__()
        self.cnn_blk = CnnBlk(num_fb, c, f, drop_rate)
        self.blk_se_1 = BlkEncoder(c, f, drop_rate)
        self.blk_se_2 = BlkEncoder(c, f, drop_rate)
        # self.blk_se_3 = BlkEncoder(c, f)
        # self.blk_se_4 = BlkEncoder(c, f)
        self.blk_head = BlkMlp(c, f, n, drop_rate)

    def forward(self, x):
        x = self.cnn_blk(x)     # 输出形状为：bth@2*c@1*f
        x = torch.squeeze(x)
        x = self.blk_se_1(x)  # Here We Are!
        x = self.blk_se_2(x)
        # x = self.blk_se_3(x)
        # x = self.blk_se_4(x)
        y = self.blk_head(x)

        return y


class CnnBlk(nn.Module):
    """
    这个CNN模块是参考文章：A Novel Data Augmentation Approach Using Mask Encoding for
    Deep Learning-Based Asynchronous SSVEP-BCI
    """
    def __init__(self, num_fb, c, f, drop_rate):
        super(CnnBlk, self).__init__()
        self.cov2d1 = nn.Conv2d(num_fb, 8, (c, 1), 1)  # 卷后形状为8@1*52
        self.bn1_1 = nn.BatchNorm2d(8)
        self.elu_1 = nn.ELU()

        self.multi_scale_1D = MultiScale1d(8, 32, 1, 1, drop_rate)

        # 自己添加的卷积层
        self.cov2d2 = nn.Conv2d(32, 2*c, (1, 1), 1)
        self.bn1_2 = nn.BatchNorm2d(2*c)
        self.elu_2 = nn.ELU()

    def forward(self, x):
        x = self.cov2d1(x)
        x = self.bn1_1(x)
        x = self.elu_1(x)

        x = self.multi_scale_1D(x)

        x = self.cov2d2(x)
        x = self.bn1_2(x)
        y = self.elu_2(x)

        return y


class MultiScale1d(nn.Module):
    def __init__(self, inc_1, out_channel, first_k, firt_step, drop_out1):
        super(MultiScale1d, self).__init__()
        self.conv1D_block_1 = Conv1dBlock(inc_1, out_channel, first_k, firt_step, drop_out1)

        # self.conv1D_block_2 = conv1D_block_(out_channel, out_channel, 32, 1, drop_out1)
        # self.conv1D_block_3 = conv1D_block_(out_channel, out_channel, 16, 1, drop_out1)
        # self.conv1D_block_4 = conv1D_block_(out_channel, out_channel, 11, 1, drop_out1)

        self.conv1D_block_2 = Conv1dBlock(out_channel, out_channel, (1, 32), 1, drop_out1)
        self.conv1D_block_3 = Conv1dBlock(out_channel, out_channel, (1, 16), 1, drop_out1)
        self.conv1D_block_4 = Conv1dBlock(out_channel, out_channel, (1, 11), 1, drop_out1)

    def forward(self, x):
        x1 = self.conv1D_block_1(x)
        x2 = self.conv1D_block_1(x)
        x3 = self.conv1D_block_1(x)
        x4 = self.conv1D_block_1(x)

        x2_2 = self.conv1D_block_2(x2)
        x3_2 = x3 + x2_2
        x3_3 = self.conv1D_block_3(x3_2)
        x4_3 = x4 + x3_3
        x4_4 = self.conv1D_block_4(x4_3)

        y = x1 + x2_2 + x3_3 + x4_4

        return y


class Conv1dBlock(nn.Module):
    def __init__(self, in_channel, out_channel, k_size, stride, drop_rate):
        super(Conv1dBlock, self).__init__()
        self.dropout_1 = nn.Dropout(drop_rate)
        self.cnn_cov1d = nn.Conv2d(in_channel, out_channel, k_size, stride, padding="same")
        # self.bn1 = nn.BatchNorm1d(out_channel)
        self.bn1 = nn.BatchNorm2d(32)
        self.elu = nn.ELU()

    def forward(self, x):
        x = self.dropout_1(x)
        x = self.cnn_cov1d(x)
        x = self.bn1(x)
        y = self.elu(x)

        return y


class BlkEncoder(nn.Module):
    def __init__(self, c, f, drop_rate):
        super(BlkEncoder, self).__init__()
        # para
        self.para_C = 2 * c
        self.C = c
        self.F = f

        # CNN module
        self.cnn_ln = nn.LayerNorm([2 * c, f])
        self.cnn_cov1d = nn.Conv1d(2 * c, 2 * c, 31, padding="same")
        self.cnn_ln2 = nn.LayerNorm([2 * c, f])
        self.cnn_gelu = nn.GELU()
        self.cnn_dropout = nn.Dropout(drop_rate)

        # Channel MLP module
        self.mlp_ln = nn.LayerNorm([2 * c, f])
        self.mlp_linear = nn.Linear(f, f)  # 这个Linear有问题？
        self.mlp_gelu = nn.GELU()
        self.mlp_dropout = nn.Dropout(drop_rate)

    def forward(self, x_0):
        # CNN module
        x = self.cnn_ln(x_0)
        x = self.cnn_cov1d(x)
        x = self.cnn_ln2(x)
        x = self.cnn_gelu(x)
        x = self.cnn_dropout(x)
        x_1 = x_0 + x

        # Channel MLP module
        x = self.mlp_ln(x_1)

        for idx in range(self.para_C):
            y = x[:, idx, :]
            y = self.mlp_linear(y)
            z = torch.unsqueeze(y, 1)
            if idx == 0:
                zz = z
            else:
                zz = torch.cat([zz, z], 1)

        x = self.mlp_gelu(zz)
        # print(np.shape(x))
        x = self.mlp_dropout(x)
        y = x_1 + x

        return y


class BlkMlp(nn.Module):
    def __init__(self, c, f, n, drop_rate):
        super(BlkMlp, self).__init__()
        self.para_N = n
        self.dropout = nn.Dropout(drop_rate)
        self.linear = nn.Linear(2 * c * f, 6 * n)
        self.ln = nn.LayerNorm(6 * n)
        self.gelu = nn.GELU()
        self.dropout2 = nn.Dropout(drop_rate)
        self.linear2 = nn.Linear(6 * n, n)

    def forward(self, x):
        x = torch.flatten(x, 1, 2)
        # print(np.shape(x))
        x = self.dropout(x)
        x = self.linear(x)
        x = self.ln(x)
        x = self.gelu(x)
        x = self.dropout2(x)
        out = self.linear2(x)

        return out