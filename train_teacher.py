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
from helper.early_stopping import EarlyStopping
from models import model_dict

from helper.util import adjust_learning_rate
from helper.loops import train_vanilla as train, validate
from dataset.dataset_loader import data_loader
from thop import profile


def parse_option():
    hostname = socket.gethostname()

    parser = argparse.ArgumentParser('argument for training')

    parser.add_argument('--num_fb', type=int, default=1, help='number of windows')
    parser.add_argument('--c', type=int, default=8, help='number of electrodes')
    parser.add_argument('--f', type=int, default=52, help='number of sampling points')
    parser.add_argument('--drop_rate', type=float, default=0.1, help='drop_rate')
    parser.add_argument('--n', type=int, default=7, help='number of categories')
    parser.add_argument('--hidden_dim', type=int, default=128, help='number of lstm hidden dim')
    parser.add_argument('--transformer_hidden_layers', type=int, default=2048, help='number of transformer hidden dim')
    parser.add_argument('--lstm_layers', type=int, default=2, help='number of lstm layers')
    parser.add_argument('--transformer_layers', type=int, default=6, help='number of gnn layers')
    parser.add_argument('--nh', type=int, default=8, help='number of multi head attention')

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
    parser.add_argument('--optimizer', type=str, default='Adam', choices=['SGD', 'Adam'], help='optimizer choice')

    # dataset
    parser.add_argument('--model', type=str, default='EEGsimnet',
                        choices=['tea_trans', 'stu_trans', 'stu_noblk', 'lenet_5', 'EEGNet', 'rawemg',
                                 'rawemgenhanced', 'EEGsimnet', 'CNNTrans', 'CNN', 'LSTM', 'TCN', 'GRU', 'Transformer',
                                 'MLP'])
    # noinspection SpellCheckingInspection
    parser.add_argument('-t', '--trial', type=int, default=0, help='the experiment id')

    opt = parser.parse_args()

    # set different learning rate from these 4 models
    if opt.model in ['MobileNetV2', 'ShuffleV1', 'ShuffleV2']:
        opt.learning_rate = 0.01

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

    opt.model_name = '{}_lr_{}_decay_{}_trial_{}'.format(opt.model, opt.learning_rate, opt.weight_decay, opt.trial)

    opt.tb_folder = os.path.join(opt.tb_path, opt.model_name)
    if not os.path.isdir(opt.tb_folder):
        os.makedirs(opt.tb_folder)

    opt.save_folder = os.path.join(opt.model_path, opt.model_name)
    if not os.path.isdir(opt.save_folder):
        os.makedirs(opt.save_folder)

    return opt


def main():
    best_acc = 0
    average_acc = []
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

    # model
    model = model_dict[opt.model]
    model = model(opt).cuda()

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total number of parameters: {total_params}")

    #  第j个人
    for j in range(17):
        print("CURRENT DATASET : ", j+1, end='   ')

        loader_tra, loader_val, loader_te0, loader_te1 = data_loader(j, examples_training,
                                                                     labels_training, examples_test0,
                                                                     labels_test0, examples_test1, labels_test1)

        # optimizer
        if opt.optimizer == 'SGD':
            optimizer = optim.SGD(model.parameters(),
                                  lr=opt.learning_rate,
                                  momentum=opt.momentum,
                                  weight_decay=opt.weight_decay)
        elif opt.optimizer == 'Adam':
            optimizer = optim.Adam(model.parameters(),
                                   lr=opt.learning_rate,
                                   weight_decay=opt.weight_decay)
        else:
            raise ValueError("Unsupported optimizer choice")

        criterion = nn.CrossEntropyLoss()

        if torch.cuda.is_available():
            model = model.cuda()
            criterion = criterion.cuda()
            cudnn.benchmark = True

        # tensorboard
        # logger = tb_logger.Logger(logdir=opt.tb_folder, flush_secs=2)

        # routine
        print("==>==>==>==>==>==>==>==> training...")
        early_stop_count = EarlyStopping()
        for epoch in range(1, opt.epochs + 1):

            adjust_learning_rate(epoch, opt, optimizer)

            time1 = time.time()
            train_acc, train_loss = train(epoch, loader_tra, model, criterion, optimizer, opt)

            time2 = time.time()
            # print('epoch {}, total time {:.2f}, Acc {:.3f}'.format(epoch, time2 - time1, train_acc))

            # logger.log_value('train_acc', train_acc, epoch)
            # logger.log_value('train_loss', train_loss, epoch)

            test_acc_0, test_acc_0_top5, test_loss_0, y_pred_0, y_true_0 = validate(loader_te0, model, criterion, opt)
            test_acc_1, test_acc_1_top5, test_loss_1, y_pred_1, y_true_1 = validate(loader_te1, model, criterion, opt)
            test_acc = (test_acc_0 + test_acc_1) / 2
            test_acc_top5 = (test_acc_0_top5 + test_acc_1_top5) / 2
            test_loss = (test_loss_0 + test_loss_1) / 2

            # logger.log_value('test_acc', test_acc, epoch)
            # logger.log_value('test_acc_top5', test_acc_top5, epoch)
            # logger.log_value('test_loss', test_loss, epoch)
            print('epoch {}, total time {:.2f}, Train_Acc {:.3f}, Train_loss {:.3f}, '
                  'Test_Acc {:.3f}, Test_loss {:.3f}'.format(epoch, time2 - time1, train_acc, train_loss,
                                                             test_acc, test_loss))

            # save the best model

            early_stop_count(test_loss, test_acc, model)
            if early_stop_count.early_stop:
                best_acc = early_stop_count.best_acc  # 获取训练过程中最高的准确率
                state = {
                    'epoch': epoch,
                    'model': model.state_dict(),
                    'best_acc': best_acc,
                    'optimizer': optimizer.state_dict(),
                    'best_loss': -early_stop_count.best_score,
                    'y_pred': y_pred_0 + y_pred_1,  # 合并两个测试集的预测标签
                    'y_true': y_true_0 + y_true_1   # 合并两个测试集的真实标签

                }
                save_file = os.path.join(opt.save_folder, '{}_sample{}_best.pth'.format(opt.model, j+1))
                print('saving the best model!')
                torch.save(state, save_file)
                break

        print('best accuracy:', best_acc)
        cumulate_acc.append(best_acc)
        average_acc = sum(cumulate_acc) / len(cumulate_acc)
        print('average accuracy: {:.3f}'.format(average_acc))

        # save model
        state = {
            'opt': opt,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
        }
        save_file = os.path.join(opt.save_folder, '{}_last.pth'.format(opt.model))
        torch.save(state, save_file)


if __name__ == '__main__':
    main()
