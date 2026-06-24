from __future__ import print_function
import argparse
import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils
from torch.autograd import Variable
import torchvision.datasets as datasets
from skimage import io
import time
from DEM_parameters import accumation, aspect, slope, hillshade, curvature, RMSE


##############################Constructor##############
class Generator(nn.Module):
    def __init__(self, nc, ngf):
        super(Generator, self).__init__()
        self.layer1 = nn.Sequential(nn.Conv2d(nc, ngf, kernel_size=4, stride=2, padding=1),
                                    nn.BatchNorm2d(ngf),
                                    nn.LeakyReLU(0.2, inplace=True))
        # 16 x 16 x 64
        self.layer2 = nn.Sequential(nn.Conv2d(ngf, ngf * 2, kernel_size=4, stride=2, padding=1),
                                    nn.BatchNorm2d(ngf * 2),
                                    nn.LeakyReLU(0.2, inplace=True))
        # 8 x 8 x 128

        self.layer3 = nn.Sequential(nn.Conv2d(ngf * 2, ngf * 4, kernel_size=4, stride=2, padding=1),
                                    nn.BatchNorm2d(ngf * 4),
                                    nn.LeakyReLU(0.2, inplace=True))
        # 4 x 4 x 256                     
        # 4 x 4 x 256
        self.layer4 = nn.Sequential(nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=4, stride=2, padding=1),
                                    nn.BatchNorm2d(ngf * 2),
                                    nn.ReLU())
        # 8 x 8 x 128
        self.layer5 = nn.Sequential(nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=4, stride=2, padding=1),
                                    nn.BatchNorm2d(ngf),
                                    nn.ReLU())
        # 16 x 16 x 64
        self.layer6 = nn.Sequential(nn.ConvTranspose2d(ngf, nc, kernel_size=4, stride=2, padding=1),
                                    nn.Tanh())
        # 32 x 32 x 1

    def forward(self, _cpLayer):
        out = self.layer1(_cpLayer)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        out = self.layer6(out)
        return out


class Discriminator(nn.Module):
    def __init__(self, nc, ndf):
        super(Discriminator, self).__init__()
        self.layer1_image = nn.Sequential(nn.Conv2d(nc, ndf // 2, kernel_size=4, stride=2, padding=1),
                                          # nn.BatchNorm2d(ndf/2),
                                          nn.LeakyReLU(0.2, inplace=True))
        # 16 x 16
        self.layer1_cp = nn.Sequential(nn.Conv2d(nc, ndf // 2, kernel_size=4, stride=2, padding=1),
                                       # nn.BatchNorm2d(ndf/2),
                                       nn.LeakyReLU(0.2, inplace=True))
        # 16 x 16
        self.layer2 = nn.Sequential(nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1),
                                    nn.BatchNorm2d(ndf * 2),
                                    nn.LeakyReLU(0.2, inplace=True))
        # 8 x 8

        self.layer3 = nn.Sequential(nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=3, padding=1),
                                    nn.BatchNorm2d(ndf * 4),
                                    nn.LeakyReLU(0.2, inplace=True))
        # 4 x 4

        self.layer4 = nn.Sequential(nn.Conv2d(ndf * 4, 1, kernel_size=4, stride=2, padding=0),
                                    nn.Sigmoid())
        # 1

    def forward(self, dem, _cpLayer):
        out_1 = self.layer1_image(dem)
        out_2 = self.layer1_cp(_cpLayer)
        out = self.layer2(torch.cat((out_1, out_2), 1))
        out = self.layer3(out)
        out = self.layer4(out)
        return out


os.environ["CUDA_VISIBLE_DEVICES"] = "0"
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='folder', help='cifar10 | cifar100 | folder')
parser.add_argument('--dataroot', type=str,
                    default='/home/yifanzhang/PycharmProjects/PyTorch-SRGAN-master_1/process_data/cgan64/DEM_Train',
                    help='path to dataset')
parser.add_argument('--batchSize', type=int, default=16, help='input batch size')
parser.add_argument('--imageSize', type=int, default=64, help='the height / width of the input image to network')
parser.add_argument('--nthread', type=int, default=1, help="number of workers/subprocess")
parser.add_argument('--upSampling', type=int, default=4, help='low to high resolution scaling factor')
parser.add_argument('--ncp', type=int, default=100, help='size of the controlpoints')
parser.add_argument('--ngf', type=int, default=64)
parser.add_argument('--ndf', type=int, default=64)
parser.add_argument('--nk', type=int, default=1, help='k times D for one G')
parser.add_argument('--niter', type=int, default=100, help='number of epochs to train for')
parser.add_argument('--nEpochs', type=int, default=100, help='number of epochs to train for')
parser.add_argument('--lr', type=float, default=0.000001, help='learning rate, default=0.0002')
parser.add_argument('--beta1', type=float, default=0.5, help='beta1 for adam. default=0.5')
parser.add_argument('--cuda', action='store_false', help='enables cuda')
parser.add_argument('--outf', type=str, default='checkpoints-p64-b16-2',
                    help='folder to output model checkpoints')
parser.add_argument('--netD', default='', help="path to netD (to continue training)")
parser.add_argument('--netG', default='', help="path to netG (to continue training)")
parser.add_argument('--npre', type=int, default=0, help="pre-training epoch times")
parser.add_argument('--logfile', default='errlog-p64-b16-cedgan-2.txt',
                    help="pre-training epoch times")

opt = parser.parse_args()
print(opt)

try:
    os.makedirs(opt.outf)
except OSError:
    pass

cudnn.benchmark = False

transform = transforms.Compose([transforms.RandomCrop(opt.imageSize),
                                transforms.ToTensor()])

normalize = transforms.Normalize(mean=[0.5], std=[0.5])

unnormalize = transforms.Normalize(mean=[-1], std=[2])

if opt.dataset == 'folder':
    # folder dataset
    dataset = datasets.ImageFolder(root=opt.dataroot, transform=transform)
elif opt.dataset == 'cifar10':
    dataset = datasets.CIFAR10(root=opt.dataroot, train=True, download=True, transform=transform)
elif opt.dataset == 'cifar100':
    dataset = datasets.CIFAR100(root=opt.dataroot, train=True, download=True, transform=transform)
assert dataset

###############   MODEL and initialization  ####################
ndf = opt.ndf
ngf = opt.ngf
ncp = opt.ncp
nc = 1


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


netD = Discriminator(nc, ndf)
netG = Generator(nc, ngf)
if (opt.netG != '' and opt.netD != ''):
    netG.load_state_dict(torch.load(opt.netG))
    netD.load_state_dict(torch.load(opt.netD))
if (opt.cuda):
    netD.cuda()
    netG.cuda()

###########   LOSS & OPTIMIZER   ##########
criterion = nn.BCELoss(size_average=True)
optimizerD = torch.optim.Adam(netD.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
optimizerG = torch.optim.Adam(netG.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))

criterionDEM = nn.MSELoss(size_average=True)

##########   GLOBAL VARIABLES   ###########
high_res_real = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)  # high resolution dem
low_res = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)  # low resolution dem
base_min_list = torch.FloatTensor(opt.batchSize, 1)
base_max_list = torch.FloatTensor(opt.batchSize, 1)
original_dem = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)  # dem
fake_dem = torch.FloatTensor(opt.batchSize, 1, opt.imageSize, opt.imageSize)

if opt.cuda:
    high_res_real.cuda()
    low_res.cuda()
    base_min_list.cuda()
    base_max_list.cuda()
    original_dem.cuda()
    fake_dem.cuda()

reallabel = torch.FloatTensor(opt.batchSize)
fakelabel = torch.FloatTensor(opt.batchSize)
real_label = 1
fake_label = 0
reallabel = Variable(reallabel)
fakelabel = Variable(fakelabel)
reallabel.data.resize_(opt.batchSize).fill_(real_label)
fakelabel.data.resize_(opt.batchSize).fill_(fake_label)

if (opt.cuda):
    reallabel = reallabel.cuda()
    fakelabel = fakelabel.cuda()

imgs_count = len(dataset.imgs)  # training dems count
# imgs_count = 48000
batchSize_count = imgs_count // opt.batchSize  # number of batchSize in each epoch
########### Training   ###########
for epoch in range(opt.npre + 1, opt.npre + opt.niter + 1):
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
            img_temp = img_temp / base_max  # (img_temp - base_min) / (base_max - base_min)  # normalize to 0-1
            bicubic_high_img_temp = bicubic_high_img_temp / base_max  # (bicubic_high_img_temp - base_min) / (base_max - base_min)  # normalize to 0-1
            high_res_real[j] = normalize(img_temp)  # -1~1
            low_res[j] = normalize(bicubic_high_img_temp)
        for k in range(0, opt.nk):
            netD.zero_grad()

            # train with real data, resize real because last batch may has less than           
            output = netD(high_res_real.cuda(),
                          low_res.cuda())  # input real image and cpLayer both bs*nc*imagesize*imagesize
            errD_real = criterion(output, reallabel)
            errD_real.backward()

            # train with fake data
            high_res_fake = netG(low_res.cuda())
            # detach gradients here so that gradients of G won't be updated
            output = netD(high_res_fake.detach().cuda(),
                          low_res.cuda())  # input fake image and cpLayer both bs*nc*imagesize*imagesize
            errD_fake = criterion(output, fakelabel)
            errD_fake.backward()

            errD = errD_fake + errD_real
            optimizerD.step()

        ########### fGx ###########
        netG.zero_grad()
        output = netD(high_res_fake.cuda(), low_res.cuda())
        errG = criterion(output, reallabel)
        errG.backward()
        optimizerG.step()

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

        ######### Status and display #########
        sys.stdout.write(
            '\r[%d/%d][%d/%d] Discriminator_Loss: %.8f Generator_Loss (Advers/demloss): %.8f/%.8f' % (
                epoch, opt.nEpochs, i, batchSize_count,
                errD.data, errG.data,
                dem_loss))
        if i % 2 == 0:
            errlog = open(opt.logfile, 'a')
            errlog.write(
                '\r[%d/%d][%d/%d] Discriminator_Loss: %.8f Generator_Loss (Advers/demloss): %.8f/%.8f' % (
                    epoch, opt.nEpochs, i, batchSize_count,
                    errD.data, errG.data,
                    dem_loss))
            errlog.close()

    sys.stdout.write(
        '\r[%d/%d][%d/%d] Discriminator_Loss: %.8f Generator_Loss (Advers/demloss): %.8f/%.8f\n' % (
            epoch, opt.nEpochs, i, batchSize_count,
            errD.data, errG.data,
            dem_loss))
    torch.save(netG.state_dict(), '%s/netG_epoch_%03d.pth' % (opt.outf, epoch))
    torch.save(netD.state_dict(), '%s/netD_epoch_%03d.pth' % (opt.outf, epoch))
