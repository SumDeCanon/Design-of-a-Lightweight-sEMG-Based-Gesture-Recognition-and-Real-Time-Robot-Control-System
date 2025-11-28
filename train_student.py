from __future__ import print_function

import os
import argparse
import socket
import time
import numpy as np

import tensorboard_logger as tb_logger
import torch
import torch.optim as optim
import torch.nn as nn
import torch.backends.cudnn as cudnn

from models import model_dict
from helper.early_stopping import EarlyStopping
from models import Lenet_5, RawEMGEnhanced

from distiller import DistillKL
from helper.util import adjust_learning_rate
from helper.loops import train_distill as train, validate
from dataset.dataset_loader import data_loader


def parse_option():
    hostname = socket.gethostname()

    parser = argparse.ArgumentParser('argument for training')

    parser.add_argument('--num_fb', type=int, default=1, help='number of windows')
    parser.add_argument('--c', type=int, default=8, help='number of electrodes')
    parser.add_argument('--f', type=int, default=52, help='number of sampling points')
    parser.add_argument('--drop_rate', type=float, default=0.5, help='drop_rate')
    parser.add_argument('--n', type=int, default=7, help='number of categories')

    parser.add_argument('--print_freq', type=int, default=100, help='print frequency')
    parser.add_argument('--tb_freq', type=int, default=500, help='tb frequency')
    parser.add_argument('--save_freq', type=int, default=100, help='save frequency')
    parser.add_argument('--batch_size', type=int, default=64, help='batch_size')
    parser.add_argument('--num_workers', type=int, default=8, help='num of workers to use')
    parser.add_argument('--epochs', type=int, default=500, help='number of training epochs')

    # optimization
    parser.add_argument('--learning_rate', type=float, default=0.05, help='learning rate')
    parser.add_argument('--lr_decay_epochs', type=str, default='150,180,210', help='where to decay lr, can be a list')
    parser.add_argument('--lr_decay_rate', type=float, default=0.1, help='decay rate for learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='weight decay')
    parser.add_argument('--momentum', type=float, default=0.9, help='momentum')

    # model
    parser.add_argument('--model_t', type=str, default='CNNTrans',
                        choices=['tea_trans', 'stu_trans', 'stu_noblk', 'lenet_5', 'EEGNet', 'rawemg',
                                 'rawemgenhanced', 'CNNTrans'])
    parser.add_argument('--model_s', type=str, default='EEGsimnet',
                        choices=['tea_trans', 'stu_trans', 'stu_noblk', 'lenet_5', 'EEGNet', 'rawemg',
                                 'rawemgenhanced', 'EEGsimnet'])
    parser.add_argument('--path_t', type=str,
                        default='E:\EmgProjects\TransformerKd\save\models',
                        help='teacher model snapshot')

    # distillation
    parser.add_argument('--distill', type=str, default='kd', choices=['kd', 'hint', 'attention', 'similarity',
                                                                      'correlation', 'vid', 'crd', 'kdsvd', 'fsp',
                                                                      'rkd', 'pkt', 'abound', 'factor', 'nst'])
    parser.add_argument('--trial', type=str, default='0', help='trial id')

    parser.add_argument('-r', '--gamma', type=float, default=0.4, help='weight for classification')
    parser.add_argument('-a', '--alpha', type=float, default=0.6, help='weight balance for KD')
    parser.add_argument('-b', '--beta', type=float, default=0, help='weight balance for other losses')

    # KL distillation
    parser.add_argument('--kd_T', type=float, default=2, help='temperature for KD distillation')

    opt = parser.parse_args()

    # # set different learning rate from these 4 models
    # if opt.model in ['MobileNetV2', 'ShuffleV1', 'ShuffleV2']:
    #     opt.learning_rate = 0.01

    # set the path according to the environment
    if hostname.startswith('visiongpu'):
        opt.model_path = '/path/to/my/model'
        opt.tb_path = '/path/to/my/tensorboard'
    else:
        opt.model_path = './save/models'
        opt.tb_path = './save/tensorboard'

    iterations = opt.lr_decay_epochs.split(',')
    opt.lr_decay_epochs = list([])
    for it in iterations:
        opt.lr_decay_epochs.append(int(it))

    opt.model_t_name = '{}_lr_{}_decay_{}_trial_{}'.format(opt.model_t, opt.learning_rate,
                                                           opt.weight_decay, opt.trial)
    opt.model_s_name = '{}_lr_{}_decay_{}_trial_{}'.format(opt.model_s, opt.learning_rate,
                                                           opt.weight_decay, opt.trial)

    opt.tb_folder = os.path.join(opt.tb_path, opt.model_s_name)
    if not os.path.isdir(opt.tb_folder):
        os.makedirs(opt.tb_folder)

    opt.save_folder = os.path.join(opt.model_path, opt.model_s_name)
    if not os.path.isdir(opt.save_folder):
        os.makedirs(opt.save_folder)

    return opt


def get_teacher_name(model_path):
    """parse teacher name"""
    segments = model_path.split('/')[-2].split('_')
    if segments[0] != 'wrn':
        return segments[0]
    else:
        return segments[0] + '_' + segments[1] + '_' + segments[2]


def load_teacher(model_path, opt):
    print('==> loading teacher model')
    model_t = get_teacher_name(model_path)
    model = model_dict[model_t](opt)
    model.load_state_dict(torch.load(model_path)['model'])
    print('==> done')
    return model


def main():
    best_acc = 0
    # average_acc = []
    cumulate_acc = []

    opt = parse_option()

    # dataloader
    # @载入myo数据集
    datasets_training = np.load("dataset/formatted_datasets/saved_evaluation_dataset_training.npy",
                                encoding="bytes", allow_pickle=True)
    examples_training, labels_training = datasets_training

    # @载入测试集test0
    datasets_test0 = np.load("dataset/formatted_datasets/saved_evaluation_dataset_test0.npy",
                             encoding="bytes", allow_pickle=True)
    examples_test0, labels_test0 = datasets_test0

    # # @载入测试集test1
    datasets_test1 = np.load("dataset/formatted_datasets/saved_evaluation_dataset_test1.npy",
                             encoding="bytes", allow_pickle=True)
    examples_test1, labels_test1 = datasets_test1

    #  第j个人
    for j in range(17):
        print("CURRENT DATASET : ", j+1, end='   ')

        loader_tra, loader_val, loader_te0, loader_te1 = data_loader(j, examples_training,
                                                                     labels_training, examples_test0,
                                                                     labels_test0, examples_test1, labels_test1)

        # model
        model_t_path = opt.path_t + '/' + opt.model_t_name + '/' + '{}_sample{}_best.pth'.format(opt.model_t, j+1)
        model_t = load_teacher(model_t_path, opt)
        # model = TeacherTransformer(opt.num_fb, opt.c, opt.f, opt.drop_rate, opt.n).cuda()
        # model = StudentTransformer(opt.num_fb, opt.c, opt.f, opt.drop_rate, opt.n).cuda()
        # model = StudentTransnoblk(opt.num_fb, opt.c, opt.f, opt.drop_rate, opt.n).cuda()
        model_s = model_dict[opt.model_s]
        model_s = model_s(opt).cuda()
        # model = EEGNet(opt.n).cuda()
        # model_s = RawEMG(opt.n).cuda()
        # model = RawEMG(opt.n).cuda()
        module_list = nn.ModuleList([])
        module_list.append(model_s)
        trainable_list = nn.ModuleList([])
        trainable_list.append(model_s)

        # optimizer
        optimizer = optim.SGD(trainable_list.parameters(),
                              lr=opt.learning_rate,
                              momentum=opt.momentum,
                              weight_decay=opt.weight_decay)

        # append teacher after optimizer to avoid weight_decay
        module_list.append(model_t)

        criterion_cls = nn.CrossEntropyLoss()
        criterion_div = DistillKL(opt.kd_T)
        if opt.distill == 'kd':
            criterion_kd = DistillKL(opt.kd_T)
        else:
            raise NotImplementedError(opt.distill)

        criterion_list = nn.ModuleList([])
        criterion_list.append(criterion_cls)  # classification loss
        criterion_list.append(criterion_div)  # KL divergence loss, original knowledge distillation
        criterion_list.append(criterion_kd)  # other knowledge distillation loss

        if torch.cuda.is_available():
            module_list.cuda()
            criterion_list.cuda()
            cudnn.benchmark = True

        # tensorboard
        logger = tb_logger.Logger(logdir=opt.tb_folder, flush_secs=2)

        # validate teacher accuracy
        teacher_acc, _, _, _, _ = validate(loader_te0, model_t, criterion_cls, opt)
        print('teacher accuracy : ', teacher_acc)

        # routine
        print("==>==>==>==>==>==>==>==> distilling...")
        early_stop_count = EarlyStopping()
        for epoch in range(1, opt.epochs + 1):

            adjust_learning_rate(epoch, opt, optimizer)

            time1 = time.time()
            train_acc, train_loss = train(epoch, loader_tra, module_list, criterion_list, optimizer, opt)
            time2 = time.time()
            # print('epoch {}, total time {:.2f}, Acc {:.3f}'.format(epoch, time2 - time1, train_acc))

            logger.log_value('train_acc', train_acc, epoch)
            logger.log_value('train_loss', train_loss, epoch)

            test_acc_0, test_acc_0_top5, test_loss_0, y_pred_0, y_true_0 = validate(loader_te0, model_s, criterion_cls, opt)
            test_acc_1, test_acc_1_top5, test_loss_1, y_pred_1, y_true_1 = validate(loader_te1, model_s, criterion_cls, opt)
            test_acc = (test_acc_0 + test_acc_1) / 2
            test_acc_top5 = (test_acc_0_top5 + test_acc_1_top5) / 2
            test_loss = (test_loss_0 + test_loss_1) / 2

            logger.log_value('test_acc', test_acc, epoch)
            logger.log_value('test_acc_top5', test_acc_top5, epoch)
            logger.log_value('test_loss', test_loss, epoch)
            print('epoch {}, total time {:.2f}, Train_Acc {:.3f}, '
                  'Test_Acc {:.3f}, Test_loss {:.3f}'.format(epoch, time2 - time1, train_acc, test_acc, test_loss))

            # save the best model
            early_stop_count(test_loss, test_acc, model_s)
            if early_stop_count.early_stop:
                best_acc = early_stop_count.best_acc  # 获取训练过程中最高的准确率
                state = {
                    'epoch': epoch,
                    'model': model_s.state_dict(),
                    'best_acc': best_acc,
                    'optimizer': optimizer.state_dict(),
                    'best_loss': -early_stop_count.best_score,
                    'y_pred': y_pred_0 + y_pred_1,  # 合并两个测试集的预测标签
                    'y_true': y_true_0 + y_true_1   # 合并两个测试集的真实标签

                }
                save_file = os.path.join(opt.save_folder, '{}_sample_distilled{}_best.pth'.format(opt.model_s, j+1))
                print('saving the best model!')
                torch.save(state, save_file)
                break

        # This best accuracy is only for printing purpose.
        # The results reported in the paper/README is from the last epoch.
        print('best accuracy:', best_acc)
        cumulate_acc.append(best_acc)
        average_acc = sum(cumulate_acc) / len(cumulate_acc)
        print('average accuracy: {:.3f}'.format(average_acc))

        # save model
        state = {
            'opt': opt,
            'model': model_s.state_dict(),
            'optimizer': optimizer.state_dict(),
        }
        save_file = os.path.join(opt.save_folder, '{}_distilled_last.pth'.format(opt.model_s))
        torch.save(state, save_file)


if __name__ == '__main__':
    main()

