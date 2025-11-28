import torch
import torch.nn as nn
import numpy as np


class Lenet_5(nn.Module):
    def __init__(self, num_class, ):
        super(Lenet_5, self).__init__()
        self._conv1 = nn.Conv2d(1, 6, kernel_size=(1, 5))
        self._pelu1 = nn.PReLU(6)
        self._pool1 = nn.MaxPool2d(kernel_size=(1, 2))

        self._conv2 = nn.Conv2d(6, 16, kernel_size=(1, 5))
        self._pelu2 = nn.PReLU(16)
        self._pool2 = nn.MaxPool2d(kernel_size=(2, 2))

        self._conv3 = nn.Conv2d(16, 64, kernel_size=(1, 5))
        self._pelu3 = nn.PReLU(64)
        self._bn1 = nn.BatchNorm2d(64)

        self._line1 = nn.Linear(1536, 640)
        self._line2 = nn.Linear(640, 240)
        self._line3 = nn.Linear(240, 140)

        self._line4 = nn.Linear(140, num_class)

        print("Number Parameters: ", self.get_n_params())

    def get_n_params(self):
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        number_params = sum([np.prod(p.size()) for p in model_parameters])
        return number_params

    def forward(self, x):
        x = self._pelu1(self._conv1(x))
        x = self._pool1(x)
        x = self._pelu2(self._conv2(x))
        x = self._pool2(x)
        x = self._pelu3(self._conv3(x))
        x = self._bn1(x)

        x = x.view(x.size(0), -1)
        x = self._line1(x)
        x = self._line2(x)
        x = self._line3(x)
        output = self._line4(x)

        return output
