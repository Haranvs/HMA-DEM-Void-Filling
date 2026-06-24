#!/usr/bin/env python
import argparse
import os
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
from models9 import Generator, Discriminator, FeatureExtractor
from skimage import io
import random
import time
from DEM_parameters import accumation, aspect, slope, hillshade, curvature, RMSE

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='folder', help='cifar10 | cifar100 | folder')
parser.add_argument('--workers', type=int, default=0, help='number of data loading workers')
parser.add_argument('--batchSize', type=int, default=16, help='input batch size')
parser.add_argument('--imageSize', type=int, default=64, help='the high resolution image size')
parser.add_argument('--upSampling', type=int, default=4, help='low to high resolution scaling factor')
parser.add_argument('--nEpochs', type=int, default=100, help='number of epochs to train for')
parser.add_argument('--generatorLR', type=float, default=0.000001, help='learning rate for generator')
parser.add_argument('--discriminatorLR', type=float, default=0.000001, help='learning rate for discriminator')
parser.add_argument('--cuda', action='store_false', help='enables cuda')
parser.add_argument('--nGPU', type=int, default=2, help='number of GPUs to use')
parser.add_argument('--dataroot', type=str,
                    default='/home/yifanzhang/PycharmProjects/PyTorch-SRGAN-master_1/process_data/cgan64/DEM_Train',
                    help='path to dataset')
parser.add_argument('--generatorWeights', type=str,
                    # default='',
                    default='./checkpoints-p64-b16-1/generator_pretrain.pth',
                    help="path to generator weights (to continue training)")
parser.add_argument('--discriminatorWeights', type=str,
                    default='',
                    # default='./checkpoints-p64-b16-2/discriminator_final_062.pth',
                    help="path to discriminator weights (to continue training)")
parser.add_argument('--out', type=str, default='checkpoints-p64-b16-srgan-1',
                    help='folder to output model checkpoints')
parser.add_argument('--logfile', default='errlog-p64-b16-srgan-1.txt',
                    help="pre-training epoch times")
parser.add_argument('--pretrain', default='pretrain-p64-b16-2.txt',
                    help="pre-training epoch times")
parser.add_argument('--river', type=int, default='1',
                    help='1 means flow accumulation loss, 0 means without flow accumulation loss')
parser.add_argument('--slope', type=int, default='1', help='1 means slope loss, 0 means without slope loss')
parser.add_argument('--aspect', type=int, default='1', help='1 means aspect loss, 0 means without aspect loss')
parser.add_argument('--curvature', type=int, default='0', help='1 means curvature loss, 0 means without curvature loss')
parser.add_argument('--hillshade', type=int, default='0', help='1 means hillshade loss, 0 means without hillshade loss')

opt = parser.parse_args()
print(opt)

try:
    os.makedirs(opt.out)
except OSError:
    pass

if torch.cuda.is_available() and not opt.cuda:
    print("WARNING: You have a CUDA device, so you should probably run with --cuda")

# maxH = 3742
# minH = 0.5

transform = transforms.Compose([transforms.RandomCrop(opt.imageSize),
                                transforms.ToTensor()])

normalize = transforms.Normalize(mean=[0.5], std=[0.5])

unnormalize = transforms.Normalize(mean=[-1], std=[2])


def write_file(filepath, target_tensor):
    with open(filepath, 'a') as af:
        num_rows, num_cols = target_tensor.shape
        for i in range(num_rows):
            for j in range(num_cols):
                af.write(str(target_tensor[i][j].item()) + ',')
            af.write('\n')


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


if opt.dataset == 'folder':
    # folder dataset
    dataset = datasets.ImageFolder(root=opt.dataroot, transform=transform)
elif opt.dataset == 'cifar10':
    dataset = datasets.CIFAR10(root=opt.dataroot, train=True, download=True, transform=transform)
elif opt.dataset == 'cifar100':
    dataset = datasets.CIFAR100(root=opt.dataroot, train=True, download=True, transform=transform)
assert dataset

pretrain = 1  # pretrain 1 or not 0
generator = Generator(16, opt.upSampling)
if opt.generatorWeights != '':
    generator.load_state_dict(torch.load(opt.generatorWeights))
    pretrain = 0  # do not pretrain
print(generator)

discriminator = Discriminator()
if opt.discriminatorWeights != '':
    discriminator.load_state_dict(torch.load(opt.discriminatorWeights))
print(discriminator)

# For the content loss
feature_extractor = FeatureExtractor(torchvision.models.vgg19(pretrained=True))
print(feature_extractor)
content_criterion = nn.MSELoss()
adversarial_criterion = nn.BCELoss()

ones_const = Variable(torch.ones(opt.batchSize, 1))

# if gpu is to be used
if opt.cuda:
    generator.cuda()
    discriminator.cuda()
    feature_extractor.cuda()
    content_criterion.cuda()
    adversarial_criterion.cuda()
    ones_const = ones_const.cuda()

optim_generator = optim.Adam(generator.parameters(), lr=opt.generatorLR)
optim_discriminator = optim.Adam(discriminator.parameters(), lr=opt.discriminatorLR)

configure(
    'logs/' + opt.dataset + '-' + str(opt.batchSize) + '-' + str(opt.generatorLR) + '-' + str(opt.discriminatorLR),
    flush_secs=5)

high_res_real = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)  # high resolution dem
low_res = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)  # low resolution dem
base_min_list = torch.FloatTensor(opt.batchSize, 1)
base_max_list = torch.FloatTensor(opt.batchSize, 1)
high_river = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)  # river
fake_river = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)
high_slope = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)  # slope
fake_slope = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)
high_aspect = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)  # aspect
fake_aspect = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)
high_curvature = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)  # curvature
fake_curvature = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)
high_hillshade = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)  # hillshade
fake_hillshade = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)
original_dem = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)  # dem
fake_dem = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)

if opt.cuda:
    high_res_real.cuda()
    low_res.cuda()
    base_min_list.cuda()
    base_max_list.cuda()
    high_river.cuda()
    fake_river.cuda()
    high_slope.cuda()
    fake_slope.cuda()
    high_aspect.cuda()
    fake_aspect.cuda()
    high_curvature.cuda()
    fake_curvature.cuda()
    high_hillshade.cuda()
    fake_hillshade.cuda()
    original_dem.cuda()
    fake_dem.cuda()

imgs_count = len(dataset.imgs)  # training dems count
# imgs_count = 48000
batchSize_count = imgs_count // opt.batchSize  # number of batchSize in each epoch

if pretrain == 1:
    # Pre-train generator using raw MSE loss
    print('Generator pre-training')
    for epoch in range(2):
        mean_generator_content_loss = 0.0

        random_ids = list(range(0, imgs_count))
        random.seed(epoch)
        random.shuffle(random_ids)  # shuffle these dems
        for i in range(batchSize_count):
            # get a batchsize of rivers and dems
            for j in range(opt.batchSize):
                img_temp, _ = dataset.imgs[random_ids[i * opt.batchSize + j]]  # get one high-resolution image
                img_temp = io.imread(img_temp)
                img_temp = torch.tensor(img_temp)  # 1*imagesize*imagesize
                original_dem[j] = img_temp
                H, W = img_temp.shape
                # low-resolution image by bicubic interpolation
                low_img_temp = Nearest(img_temp, H // opt.upSampling, W // opt.upSampling)
                base_min = np.min(low_img_temp)
                base_max = np.max(low_img_temp)
                base_max_list[j] = base_max
                base_min_list[j] = base_min
                bicubic_high_img_temp = torch.tensor(resample_to_largeextent(low_img_temp, H, W))
                bicubic_high_img_temp = np.reshape(bicubic_high_img_temp, (1, H, W))
                bicubic_high_img_temp = bicubic_high_img_temp.type(torch.FloatTensor)
                img_temp = np.reshape(img_temp, (1, H, W))
                img_temp = img_temp / base_max
                # img_temp = (img_temp - minH) / (maxH - minH)
                # img_temp = (img_temp - base_min) / (base_max - base_min)  # normalize to 0-1
                # write_file('cc.txt', np.reshape(img_temp, (H, W)))
                bicubic_high_img_temp = bicubic_high_img_temp / base_max
                # bicubic_high_img_temp = (bicubic_high_img_temp - base_min) / (base_max - base_min)  # normalize to 0-1
                # bicubic_high_img_temp = (bicubic_high_img_temp - minH) / (maxH - minH)
                high_res_real[j] = normalize(img_temp)  # -1~1
                low_res[j] = normalize(bicubic_high_img_temp)

            if opt.cuda:
                high_res_real = Variable(high_res_real.cuda())
                high_res_fake = generator(low_res.cuda())
            else:
                high_res_real = Variable(high_res_real)
                high_res_fake = generator(Variable(low_res))

            ######### Train generator #########
            generator.zero_grad()

            generator_content_loss = content_criterion(high_res_fake, high_res_real)
            mean_generator_content_loss += generator_content_loss.data

            generator_content_loss.backward()
            optim_generator.step()

            ######### Status and display #########
            dem_loss = 0
            for j in range(opt.batchSize):
                high_res_fake_unnormalize = torch.FloatTensor(3, opt.imageSize, opt.imageSize)
                if opt.cuda:
                    high_res_fake_unnormalize.cuda()
                high_res_fake_unnormalize[0:1, :, :] = high_res_fake[j]
                high_res_fake_unnormalize[1:2, :, :] = high_res_fake[j]
                high_res_fake_unnormalize[2:3, :, :] = high_res_fake[j]
                high_res_fake_unnormalize = unnormalize(high_res_fake_unnormalize.data)
                high_res_fake_unnormalize = high_res_fake_unnormalize * base_max_list[j]  # 还原的fake_dem
                high_res_fake_unnormalize = torch.tensor(np.reshape(high_res_fake_unnormalize[0:1, :, :], (H, W)))
                fake_dem[j] = high_res_fake_unnormalize
                dem_loss += RMSE(original_dem[j], fake_dem[j])

            dem_loss = dem_loss / opt.batchSize

            sys.stdout.write(
                '\r[%d/%d][%d/%d] Generator_MSE_Loss/DEM_loss: %.8f/%.4f' % (
                    epoch, 2, i, batchSize_count, generator_content_loss.data, dem_loss))

            errlog = open(opt.pretrain, 'a')
            errlog.write('\r[%d/%d][%d/%d] Generator_MSE_Loss/DEM_loss: %.8f/%.4f' % (
                epoch, 2, i, batchSize_count, generator_content_loss.data, dem_loss))
            errlog.close()

        sys.stdout.write('\r[%d/%d][%d/%d] Generator_MSE_Loss/DEM_loss: %.8f/%.4f\n' % (
            epoch, 2, i, batchSize_count, mean_generator_content_loss / batchSize_count, dem_loss))
        log_value('generator_mse_loss', mean_generator_content_loss / batchSize_count, epoch)

    # Do checkpointing
    torch.save(generator.state_dict(), '%s/generator_pretrain.pth' % opt.out)

# SRGAN training
optim_generator = optim.Adam(generator.parameters(), lr=opt.generatorLR * 0.1)
optim_discriminator = optim.Adam(discriminator.parameters(), lr=opt.discriminatorLR * 0.1)

print('SRGAN training')
for epoch in range(0, opt.nEpochs):
    mean_generator_content_loss = 0.0
    mean_generator_adversarial_loss = 0.0
    mean_generator_river_loss = 0.0
    mean_generator_slope_loss = 0.0
    mean_generator_aspect_loss = 0.0
    mean_generator_curvature_loss = 0.0
    mean_generator_hillshade_loss = 0.0
    mean_generator_total_loss = 0.0
    mean_discriminator_loss = 0.0

    random_ids = list(range(0, imgs_count))
    random.seed(epoch)
    random.shuffle(random_ids)  # shuffle these dems
    for i in range(batchSize_count):
        # get a batchsize of rivers and dems
        for j in range(opt.batchSize):
            img_temp, _ = dataset.imgs[random_ids[i * opt.batchSize + j]]  # get one high-resolution image
            img_temp = io.imread(img_temp)
            img_temp = torch.tensor(img_temp)  # 1*imagesize*imagesize
            original_dem[j] = img_temp
            if (opt.river == 1):
                high_river[j] = torch.tensor(accumation(img_temp))
            if (opt.slope == 1):
                high_slope[j] = torch.tensor(slope(img_temp, 10))
            if (opt.aspect == 1):
                t_aspect = aspect(img_temp, 10)
                high_aspect[j] = torch.tensor(t_aspect)
            if (opt.curvature == 1):
                high_curvature[j] = torch.tensor(curvature(img_temp, 10))
            if (opt.hillshade == 1):
                high_hillshade[j] = torch.tensor(hillshade(img_temp, 10))
            H, W = img_temp.shape
            # low-resolution image by bicubic interpolation
            low_img_temp = Nearest(img_temp, H // opt.upSampling, W // opt.upSampling)
            base_min = np.min(low_img_temp)
            base_max = np.max(low_img_temp)
            base_max_list[j] = base_max
            base_min_list[j] = base_min
            bicubic_high_img_temp = torch.tensor(resample_to_largeextent(low_img_temp, H, W))
            bicubic_high_img_temp = np.reshape(bicubic_high_img_temp, (1, H, W))
            bicubic_high_img_temp = bicubic_high_img_temp.type(torch.FloatTensor)
            img_temp = np.reshape(img_temp, (1, H, W))
            img_temp = img_temp / base_max
            # img_temp = (img_temp - base_min) / (base_max - base_min)  # normalize to 0-1
            bicubic_high_img_temp = bicubic_high_img_temp / base_max
            # bicubic_high_img_temp = (bicubic_high_img_temp - base_min) / (base_max - base_min)  # normalize to 0-1
            high_res_real[j] = normalize(img_temp)  # -1~1
            low_res[j] = normalize(bicubic_high_img_temp)

        # Generate real and fake inputs
        if opt.cuda:
            high_res_real = Variable(high_res_real.cuda())
            high_res_fake = generator(low_res.cuda())
            target_real = Variable(torch.rand(opt.batchSize, 1) * 0.5 + 0.7).cuda()
            target_fake = Variable(torch.rand(opt.batchSize, 1) * 0.3).cuda()
        else:
            high_res_real = Variable(high_res_real)
            high_res_fake = generator(Variable(low_res))
            target_real = Variable(torch.rand(opt.batchSize, 1) * 0.5 + 0.7)
            target_fake = Variable(torch.rand(opt.batchSize, 1) * 0.3)

        ######### Train discriminator #########
        discriminator.zero_grad()

        discriminator_loss = adversarial_criterion(discriminator(high_res_real), target_real) + \
                             adversarial_criterion(discriminator(Variable(high_res_fake.data)), target_fake)
        mean_discriminator_loss += discriminator_loss.data

        discriminator_loss.backward()
        optim_discriminator.step()

        ######### Train generator #########
        generator.zero_grad()

        high_dem_3c = torch.FloatTensor(opt.batchSize, 3, opt.imageSize, opt.imageSize)
        fake_dem_3c = torch.FloatTensor(opt.batchSize, 3, opt.imageSize, opt.imageSize)
        if opt.cuda:
            high_dem_3c.cuda()
            fake_dem_3c.cuda()
        high_dem_3c[:, 0:1, :, :] = high_res_real
        high_dem_3c[:, 1:2, :, :] = high_res_real
        high_dem_3c[:, 2:3, :, :] = high_res_real
        fake_dem_3c[:, 0:1, :, :] = high_res_fake
        fake_dem_3c[:, 1:2, :, :] = high_res_fake
        fake_dem_3c[:, 2:3, :, :] = high_res_fake

        real_features = Variable(feature_extractor(high_dem_3c.cuda()).data)
        fake_features = feature_extractor(fake_dem_3c.cuda())

        generator_content_loss = content_criterion(high_res_fake, high_res_real) + 0.006 * content_criterion(
            fake_features, real_features)
        mean_generator_content_loss += generator_content_loss.data
        generator_adversarial_loss = adversarial_criterion(discriminator(high_res_fake), ones_const)
        mean_generator_adversarial_loss += generator_adversarial_loss.data

        dem_loss = 0
        for j in range(opt.batchSize):
            high_res_fake_unnormalize = torch.FloatTensor(3, opt.imageSize, opt.imageSize)
            if opt.cuda:
                high_res_fake_unnormalize.cuda()
            high_res_fake_unnormalize[0:1, :, :] = high_res_fake[j]
            high_res_fake_unnormalize[1:2, :, :] = high_res_fake[j]
            high_res_fake_unnormalize[2:3, :, :] = high_res_fake[j]
            high_res_fake_unnormalize = unnormalize(high_res_fake_unnormalize.data)
            high_res_fake_unnormalize = high_res_fake_unnormalize * base_max_list[j]  # 还原的fake_dem
            high_res_fake_unnormalize = torch.tensor(np.reshape(high_res_fake_unnormalize[0:1, :, :], (H, W)))
            fake_dem[j] = high_res_fake_unnormalize
            dem_loss += RMSE(original_dem[j], fake_dem[j])
            if (opt.river == 1):
                fake_river[j] = torch.tensor(accumation(high_res_fake_unnormalize))
            if (opt.slope == 1):
                fake_slope[j] = torch.tensor(slope(high_res_fake_unnormalize, 10))
            if (opt.aspect == 1):
                fake_aspect[j] = torch.tensor(aspect(high_res_fake_unnormalize, 10))  # / base_max_aspect[j]
            if (opt.curvature == 1):
                fake_curvature[j] = torch.tensor(curvature(high_res_fake_unnormalize, 10))
            if (opt.hillshade == 1):
                fake_hillshade[j] = torch.tensor(hillshade(high_res_fake_unnormalize, 10))

        dem_loss = dem_loss / opt.batchSize

        generator_river_loss = torch.tensor(0)
        generator_slope_loss = torch.zeros(0)
        generator_aspect_loss = torch.tensor(0)
        generator_curvature_loss = torch.tensor(0)
        generator_hillshade_loss = torch.tensor(0)

        if (opt.river == 1):
            generator_river_loss = content_criterion(high_river, fake_river)
            mean_generator_river_loss += generator_river_loss
        if (opt.slope == 1):
            generator_slope_loss = content_criterion(high_slope, fake_slope)
            mean_generator_slope_loss += generator_slope_loss
        if (opt.aspect == 1):
            generator_aspect_loss = content_criterion(high_aspect, fake_aspect)
            mean_generator_aspect_loss += generator_aspect_loss
        if (opt.curvature == 1):
            generator_curvature_loss = content_criterion(high_curvature, fake_curvature)
            mean_generator_curvature_loss += generator_curvature_loss
        if (opt.hillshade == 1):
            generator_hillshade_loss = content_criterion(high_hillshade, fake_hillshade)
            mean_generator_hillshade_loss += generator_hillshade_loss

        # generator_total_loss = 0 * generator_content_loss + 0 * generator_river_loss + 1 * generator_slope_loss + 0 * generator_aspect_loss + 0 * generator_curvature_loss + 0 * generator_hillshade_loss + 0 * generator_adversarial_loss
        generator_total_loss = generator_content_loss + 1e-3 * generator_adversarial_loss
        mean_generator_total_loss += generator_total_loss.data

        generator_total_loss.backward()
        optim_generator.step()
        # para = list(generator.parameters())
        # print(para[0])
        ######### Status and display #########
        sys.stdout.write(
            '\r[%d/%d][%d/%d] Discriminator_Loss: %.8f Generator_Loss (Content/Advers/river/slope/aspect/curvature/hillshade/Total/demloss): %.8f/%.4f/%.4f/%.4f/%.4f/%.4f/%.4f/%.8f/%.4f' % (
                epoch, opt.nEpochs, i, batchSize_count,
                discriminator_loss.data, generator_content_loss.data, generator_adversarial_loss.data,
                generator_river_loss.data,
                generator_slope_loss.data,
                generator_aspect_loss.data,
                generator_curvature_loss.data,
                generator_hillshade_loss.data,
                generator_total_loss.data,
                dem_loss))
        if i % 2 == 0:
            errlog = open(opt.logfile, 'a')
            errlog.write(
                '\r[%d/%d][%d/%d] Discriminator_Loss: %.8f Generator_Loss (Content/Advers/river/slope/aspect/curvature/hillshade/Total/demloss): %.8f/%.8f/%.8f/%.8f/%.8f/%.8f/%.8f/%.8f/%.8f' % (
                    epoch, opt.nEpochs, i, batchSize_count,
                    discriminator_loss.data, generator_content_loss.data, generator_adversarial_loss.data,
                    generator_river_loss.data,
                    generator_slope_loss.data,
                    generator_aspect_loss.data,
                    generator_curvature_loss.data,
                    generator_hillshade_loss.data,
                    generator_total_loss.data,
                    dem_loss))
            errlog.close()

    sys.stdout.write(
        '\r[%d/%d][%d/%d] Discriminator_Loss: %.8f Generator_Loss (Content/Advers/river/slope/aspect/curvature/hillshade/Total/demloss): %.8f/%.8f/%.8f/%.8f/%.8f/%.8f/%.8f/%.8f/%.8f\n' % (
            epoch, opt.nEpochs, i, batchSize_count,
            discriminator_loss.data, generator_content_loss.data, generator_adversarial_loss.data,
            generator_river_loss.data,
            generator_slope_loss.data,
            generator_aspect_loss.data,
            generator_curvature_loss.data,
            generator_hillshade_loss.data,
            generator_total_loss.data,
            dem_loss))

    log_value('generator_content_loss', mean_generator_content_loss / batchSize_count, epoch)
    log_value('generator_adversarial_loss', mean_generator_adversarial_loss / batchSize_count, epoch)
    log_value('generator_river_loss', mean_generator_river_loss / batchSize_count, epoch)
    log_value('generator_slope_loss', mean_generator_slope_loss / batchSize_count, epoch)
    log_value('generator_aspect_loss', mean_generator_aspect_loss / batchSize_count, epoch)
    log_value('generator_curvature_loss', mean_generator_curvature_loss / batchSize_count, epoch)
    log_value('generator_hillshade_loss', mean_generator_hillshade_loss / batchSize_count, epoch)
    log_value('generator_total_loss', mean_generator_total_loss / batchSize_count, epoch)
    log_value('discriminator_loss', mean_discriminator_loss / batchSize_count, epoch)

    # Do checkpointing
    torch.save(generator.state_dict(), '%s/generator_final_%03d.pth' % (opt.out, epoch))
    torch.save(discriminator.state_dict(), '%s/discriminator_final_%03d.pth' % (opt.out, epoch))
