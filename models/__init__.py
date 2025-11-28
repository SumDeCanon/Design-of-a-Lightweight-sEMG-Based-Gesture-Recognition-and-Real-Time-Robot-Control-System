from .tea_transformer import TeacherTransformer
from .stu_transformer import StudentTransformer
from .stu_trans_noblk import StudentTransnoblk
from .lenet_5 import Lenet_5
from .eegnet import EEGNet
from .raw_emg_enhanced import RawEMGEnhanced
from .raw_emg import RawEMG
from .eegsimnet import EEGsimnet
from .cnn_transformer import CNNTransformerModel
from .cnn import CNN
from .lstm import LSTMClassifier
from .tcn import TemporalConvNet
from .gru import GRUClassifier
from .transformer import TransformerModel
from .mlp import MLPClassifier

model_dict = {
    'TeacherTransformer': TeacherTransformer,
    'StudentTransformer': StudentTransformer,
    'StudentTransnoblk': StudentTransnoblk,
    'Lenet_5': Lenet_5,
    'EEGNet': EEGNet,
    'rawemgenhanced': RawEMGEnhanced,
    'RawEMG': RawEMG,
    'EEGsimnet': EEGsimnet,
    'CNNTrans': CNNTransformerModel,
    'CNN': CNN,
    'LSTM': LSTMClassifier,
    'TCN': TemporalConvNet,
    'GRU': GRUClassifier,
    'Transformer': TransformerModel,
    'MLP': MLPClassifier
}
