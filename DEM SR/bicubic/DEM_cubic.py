#!/usr/bin/env python
import argparse
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
import sys
import math
import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import torch.nn as nn
from torch.autograd import Variable
import numpy as np
import torchvision
import torchvision.datasets as datasets
import torchvision.transforms as transforms
# import cv2
from tensorboard_logger import configure, log_value
from skimage import io
import random
import time
from DEM_parameters import accumation, aspect, slope, hillshade, curvature, RMSE, getdis


def resample_to_largeextent(img, output_row, output_col):
    input_row, input_col = img.shape  # 输入图像的尺寸（行、列）
    scale = output_row // input_row
    # 输出图像的尺寸
    output_signal = np.zeros((output_row, output_col))  # 输出图片
    for i in range(input_row):
        for j in range(input_col):
            xcenter = i * scale
            ycenter = j * scale
            for k in range(scale):
                for l in range(scale):
                    output_signal[xcenter + k, ycenter + l] = img[i, j]
    return output_signal


def Nearest(img, bigger_height, bigger_width):
    near_img = np.zeros(shape=(bigger_height, bigger_width), dtype=np.float64)
    for i in range(0, bigger_height):
        for j in range(0, bigger_width):
            row = (i / bigger_height) * img.shape[0]
            col = (j / bigger_width) * img.shape[1]
            near_row = round(row)
            near_col = round(col)
            if near_row == img.shape[0] or near_col == img.shape[1]:
                near_row -= 1
                near_col -= 1
            near_img[i][j] = img[near_row][near_col]
    return near_img


def RMSE(dem1, dem2):
    row = dem1.shape[0]
    column = dem1.shape[1]
    rmse = 0
    for i in range(row):
        for j in range(column):
            rmse += math.pow((dem1[i][j] - dem2[i][j]), 2)
    rmse = math.sqrt(rmse / (row * column))
    return rmse


# Interpolation kernel
def u(s, a):
    if (abs(s) >= 0) & (abs(s) <= 1):
        return (a + 2) * (abs(s) ** 3) - (a + 3) * (abs(s) ** 2) + 1
    elif (abs(s) > 1) & (abs(s) <= 2):
        return a * (abs(s) ** 3) - (5 * a) * (abs(s) ** 2) + (8 * a) * abs(s) - 4 * a
    return 0


# Paddnig
def padding(img, H, W, C):
    zimg = np.zeros((H + 4, W + 4, C))
    zimg[2:H + 2, 2:W + 2, :C] = img
    # Pad the first/last two col and row
    zimg[2:H + 2, 0:2, :C] = img[:, 0:1, :C]
    zimg[H + 2:H + 4, 2:W + 2, :] = img[H - 1:H, :, :]
    zimg[2:H + 2, W + 2:W + 4, :] = img[:, W - 1:W, :]
    zimg[0:2, 2:W + 2, :C] = img[0:1, :, :C]
    # Pad the missing eight points
    zimg[0:2, 0:2, :C] = img[0, 0, :C]
    zimg[H + 2:H + 4, 0:2, :C] = img[H - 1, 0, :C]
    zimg[H + 2:H + 4, W + 2:W + 4, :C] = img[H - 1, W - 1, :C]
    zimg[0:2, W + 2:W + 4, :C] = img[0, W - 1, :C]
    return zimg


# Bicubic operation
def bicubic(img, ratio):
    a = -1 / 2
    # Get image size
    H, W, C = img.shape
    img = padding(img, H, W, C)
    # Create new image
    dH = math.floor(H * ratio)
    dW = math.floor(W * ratio)
    dst = np.zeros((dH, dW, 3))
    h = 1 / ratio
    inc = 0
    for c in range(C):
        for j in range(dH):
            for i in range(dW):
                x, y = i * h + 2, j * h + 2

                x1 = 1 + x - math.floor(x)
                x2 = x - math.floor(x)
                x3 = math.floor(x) + 1 - x
                x4 = math.floor(x) + 2 - x

                y1 = 1 + y - math.floor(y)
                y2 = y - math.floor(y)
                y3 = math.floor(y) + 1 - y
                y4 = math.floor(y) + 2 - y

                mat_l = np.matrix([[u(x1, a), u(x2, a), u(x3, a), u(x4, a)]])
                mat_m = np.matrix([[img[int(y - y1), int(x - x1), c], img[int(y - y2), int(x - x1), c],
                                    img[int(y + y3), int(x - x1), c], img[int(y + y4), int(x - x1), c]],
                                   [img[int(y - y1), int(x - x2), c], img[int(y - y2), int(x - x2), c],
                                    img[int(y + y3), int(x - x2), c], img[int(y + y4), int(x - x2), c]],
                                   [img[int(y - y1), int(x + x3), c], img[int(y - y2), int(x + x3), c],
                                    img[int(y + y3), int(x + x3), c], img[int(y + y4), int(x + x3), c]],
                                   [img[int(y - y1), int(x + x4), c], img[int(y - y2), int(x + x4), c],
                                    img[int(y + y3), int(x + x4), c], img[int(y + y4), int(x + x4), c]]])
                mat_r = np.matrix([[u(y1, a)], [u(y2, a)], [u(y3, a)], [u(y4, a)]])
                dst[j, i, c] = np.dot(np.dot(mat_l, mat_m), mat_r)
    return dst


def write_file(filepath, target_tensor):
    with open(filepath, 'a') as af:
        num_rows, num_cols = target_tensor.shape
        for i in range(num_rows):
            for j in range(num_cols):
                af.write(str(target_tensor[i][j].item()) + ',')
            af.write('\n')


# test = torch.tensor(TEST_ARRAY)
# zz = flowdir_d8(test)
# dd = accumation(zz)

transform = transforms.Compose([transforms.ToTensor()])
parser = argparse.ArgumentParser()
parser.add_argument('--dataroot', type=str,
                    default='/home/yifanzhang/PycharmProjects/PyTorch-SRGAN-master_1/process_data/cgan64/DEM_Test',
                    help='path to dataset')
parser.add_argument('--imageSize', type=int, default=64, help='the low resolution image size')
parser.add_argument('--upSampling', type=int, default=4, help='low to high resolution scaling factor')
parser.add_argument('--logfile', default='bicubic_distance.txt', help="pre-training epoch times")
opt = parser.parse_args()

dataset = datasets.ImageFolder(root=opt.dataroot, transform=transform)

# imgs_count = 48000
imgs_count = len(dataset.imgs)  # training dems count
random_ids = list(range(0, imgs_count))
random.seed(10)
random.shuffle(random_ids)  # shuffle these dems

for i in range(imgs_count):
    img_temp, _ = dataset.imgs[random_ids[i]]  # get one high-resolution image
    img_temp = io.imread(img_temp)
    img_temp = torch.tensor(img_temp)  # 1*imagesize*imagesize
    H, W = img_temp.shape
    high_river = torch.tensor(accumation(img_temp))
    high_slope = torch.tensor(slope(img_temp, 10))
    high_aspect = torch.tensor(aspect(img_temp, 10))

    low_img = Nearest(img_temp, opt.imageSize // opt.upSampling, opt.imageSize // opt.upSampling)
    low_img = np.reshape(low_img, (opt.imageSize // opt.upSampling, opt.imageSize // opt.upSampling, 1))
    bicubic_img = bicubic(low_img, opt.upSampling)
    bicubic_img = torch.tensor(np.reshape(bicubic_img[:, :, 0:1], (opt.imageSize, opt.imageSize)))
    [maxdis, mindis] = getdis(img_temp, bicubic_img)

    errlog = open(opt.logfile, 'a')
    errlog.write(
        '\r imageid: %d maxdis: %.4f mindis: %.4f ' % (
            random_ids[i],
            maxdis, mindis,
        ))
    errlog.close()

    # output = [2091, 11, 3625, 3099, 4342]
    # if (output.__contains__(random_ids[i])):
    #     # write_file('bicubic_original-1.txt', torch.tensor(np.reshape(img_temp, (H, W))))
    #     write_file('bicubic_fake-1.txt', torch.tensor(np.reshape(bicubic_img, (H, W))))

    # fake_river = torch.tensor(accumation(bicubic_img))
    # river_loss = RMSE(fake_river, high_river)
    # fake_slope = torch.tensor(slope(bicubic_img, 10))
    # slope_loss = RMSE(fake_slope, high_slope)
    # fake_aspect = torch.tensor(aspect(bicubic_img, 10))
    # aspect_loss = RMSE(fake_aspect, high_aspect)
    #
    # rmse = RMSE(img_temp, torch.tensor(bicubic_img))
    # errlog = open(opt.logfile, 'a')
    # errlog.write(
    #     '\r imageid: %d demloss: %.4f riverloss: %.4f slopeloss: %.4f aspectloss: %.4f' % (
    #         random_ids[i],
    #         rmse, river_loss, slope_loss, aspect_loss
    #     ))
    # errlog.close()
    print('%d %d' % (i, imgs_count))
    # a_file('result_bicubic.txt', bicubic_img)
