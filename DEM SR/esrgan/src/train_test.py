import torch
from torch.optim.adam import Adam
from model.ESRGAN import ESRGAN
from model.Discriminator import Discriminator
import os
from glob import glob
import torch.nn as nn
from torchvision.utils import save_image
from loss.loss import PerceptualLoss
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import random
from skimage import io
import numpy as np
from DEM_parameters import accumation, aspect, slope, hillshade, curvature, RMSE, getdis
import sys


def write_file(filepath, target_tensor):
    with open(filepath, 'a') as af:
        num_rows, num_cols = target_tensor.shape
        for i in range(num_rows):
            for j in range(num_cols):
                af.write(str(target_tensor[i][j].item()) + ',')
            af.write('\n')


transform = transforms.Compose([transforms.RandomCrop(64),
                                transforms.ToTensor()])

normalize = transforms.Normalize(mean=[0.5], std=[0.5])

unnormalize = transforms.Normalize(mean=[-1], std=[2])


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


class Trainer:
    def __init__(self, config, data_loader):
        self.logfile = config.logfile
        self.dataroot = config.dataroot
        self.device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
        self.num_epoch = config.num_epoch
        self.epoch = config.epoch
        self.image_size = config.image_size
        self.data_loader = data_loader
        self.checkpoint_dir = config.checkpoint_dir
        self.batch_size = config.batch_size
        self.sample_dir = config.sample_dir
        self.nf = config.nf
        self.scale_factor = config.scale_factor

        if config.is_perceptual_oriented:
            self.lr = config.p_lr
            self.content_loss_factor = config.p_content_loss_factor
            self.perceptual_loss_factor = config.p_perceptual_loss_factor
            self.adversarial_loss_factor = config.p_adversarial_loss_factor
            self.decay_iter = config.p_decay_iter
        else:
            self.lr = config.g_lr
            self.content_loss_factor = config.g_content_loss_factor
            self.perceptual_loss_factor = config.g_perceptual_loss_factor
            self.adversarial_loss_factor = config.g_adversarial_loss_factor
            self.decay_iter = config.g_decay_iter

        self.build_model()
        # self.optimizer_generator = Adam(self.generator.parameters(), lr=self.lr, betas=(config.b1, config.b2),
        #                                 weight_decay=config.weight_decay)
        # self.optimizer_discriminator = Adam(self.discriminator.parameters(), lr=self.lr, betas=(config.b1, config.b2),
        #                                     weight_decay=config.weight_decay)
        #
        # self.lr_scheduler_generator = torch.optim.lr_scheduler.MultiStepLR(self.optimizer_generator, self.decay_iter)
        # self.lr_scheduler_discriminator = torch.optim.lr_scheduler.MultiStepLR(self.optimizer_discriminator,
        #                                                                        self.decay_iter)

    def train(self):
        total_step = len(self.data_loader)
        adversarial_criterion = nn.BCEWithLogitsLoss().to(self.device)
        content_criterion = nn.L1Loss().to(self.device)
        perception_criterion = PerceptualLoss().to(self.device)
        self.generator.train()
        self.discriminator.train()
        self.generator.to(self.device)
        self.discriminator.to(self.device)

        high_resolution = torch.FloatTensor(self.batch_size, 1, self.image_size, self.image_size)  # high resolution dem
        low_resolution = torch.FloatTensor(self.batch_size, 1, self.image_size // self.scale_factor,
                                           self.image_size // self.scale_factor)  # low resolution dem
        base_min_list = torch.FloatTensor(self.batch_size, 1)
        base_max_list = torch.FloatTensor(self.batch_size, 1)
        original_dem = torch.FloatTensor(self.batch_size, 1, self.image_size, self.image_size)  # dem
        fake_dem = torch.FloatTensor(self.batch_size, 1, self.image_size, self.image_size)
        high_river = torch.FloatTensor(self.batch_size, 1, self.image_size, self.image_size)  # river
        fake_river = torch.FloatTensor(self.batch_size, 1, self.image_size, self.image_size)
        high_slope = torch.FloatTensor(self.batch_size, 1, self.image_size, self.image_size)  # slope
        fake_slope = torch.FloatTensor(self.batch_size, 1, self.image_size, self.image_size)
        high_aspect = torch.FloatTensor(self.batch_size, 1, self.image_size, self.image_size)  # aspect
        fake_aspect = torch.FloatTensor(self.batch_size, 1, self.image_size, self.image_size)

        high_resolution.to(self.device)
        low_resolution.to(self.device)
        base_min_list.to(self.device)
        base_max_list.to(self.device)
        original_dem.to(self.device)
        fake_dem.to(self.device)
        high_river.to(self.device)
        fake_river.to(self.device)
        high_slope.to(self.device)
        fake_slope.to(self.device)
        high_aspect.to(self.device)
        fake_aspect.to(self.device)

        for epoch in range(self.epoch, self.num_epoch):
            # if not os.path.exists(os.path.join(self.sample_dir, str(epoch))):
            #     os.makedirs(os.path.join(self.sample_dir, str(epoch)))

            dataset = datasets.ImageFolder(root=self.dataroot, transform=transform)
            imgs_count = len(dataset.imgs)  # training dems count
            # imgs_count = 48000
            batchSize_count = imgs_count // self.batch_size  # number of batchSize in each epoch
            random_ids = list(range(0, imgs_count))
            random.seed(10)
            random.shuffle(random_ids)  # shuffle these dems
            for i in range(batchSize_count):
                # get a batchsize of rivers and dems
                for j in range(self.batch_size):
                    img_temp, _ = dataset.imgs[random_ids[i * self.batch_size + j]]  # get one high-resolution image
                    img_temp = io.imread(img_temp)
                    img_temp = torch.tensor(img_temp)  # 1*imagesize*imagesize
                    original_dem[j] = img_temp
                    high_river[j] = torch.tensor(accumation(img_temp))
                    high_slope[j] = torch.tensor(slope(img_temp, 10))
                    high_aspect[j] = torch.tensor(aspect(img_temp, 10))
                    H, W = img_temp.shape
                    # low-resolution image by bicubic interpolation
                    low_img_temp = Nearest(img_temp, H // self.scale_factor, W // self.scale_factor)
                    base_min = np.min(low_img_temp)
                    base_max = np.max(low_img_temp)
                    base_max_list[j] = base_max
                    base_min_list[j] = base_min
                    # bicubic_high_img_temp = torch.tensor(resample_to_largeextent(low_img_temp, H, W))
                    bicubic_high_img_temp = torch.tensor(low_img_temp)
                    bicubic_high_img_temp = np.reshape(bicubic_high_img_temp,
                                                       (1, H // self.scale_factor, W // self.scale_factor))
                    bicubic_high_img_temp = bicubic_high_img_temp.type(torch.FloatTensor)
                    img_temp = np.reshape(img_temp, (1, H, W))
                    img_temp = img_temp / base_max  # (img_temp - base_min) / (base_max - base_min)  # normalize to 0-1
                    bicubic_high_img_temp = bicubic_high_img_temp / base_max  # (bicubic_high_img_temp - base_min) / (base_max - base_min)  # normalize to 0-1
                    high_resolution[j] = normalize(img_temp)  # -1~1
                    low_resolution[j] = normalize(bicubic_high_img_temp)

                # real_labels = torch.ones((high_resolution.size(0), 1)).to(self.device)
                # fake_labels = torch.zeros((high_resolution.size(0), 1)).to(self.device)

                ##########################
                #   training generator   #
                ##########################
                # self.optimizer_generator.zero_grad()
                fake_high_resolution = self.generator(low_resolution.to(self.device))
                # score_real = self.discriminator(high_resolution.to(self.device))
                # score_fake = self.discriminator(fake_high_resolution.to(self.device))
                # discriminator_rf = score_real - score_fake.mean()
                # discriminator_fr = score_fake - score_real.mean()
                #
                # adversarial_loss_rf = adversarial_criterion(discriminator_rf, fake_labels)
                # adversarial_loss_fr = adversarial_criterion(discriminator_fr, real_labels)
                # adversarial_loss = (adversarial_loss_fr + adversarial_loss_rf) / 2
                #
                # high_dem_3c = torch.FloatTensor(self.batch_size, 3, self.image_size, self.image_size)
                # fake_dem_3c = torch.FloatTensor(self.batch_size, 3, self.image_size, self.image_size)
                # high_dem_3c.to(self.device)
                # fake_dem_3c.to(self.device)
                #
                # high_dem_3c[:, 0:1, :, :] = high_resolution
                # high_dem_3c[:, 1:2, :, :] = high_resolution
                # high_dem_3c[:, 2:3, :, :] = high_resolution
                # fake_dem_3c[:, 0:1, :, :] = fake_high_resolution
                # fake_dem_3c[:, 1:2, :, :] = fake_high_resolution
                # fake_dem_3c[:, 2:3, :, :] = fake_high_resolution

                # perceptual_loss = perception_criterion(high_dem_3c.to(self.device), fake_dem_3c.to(self.device))
                # content_loss = content_criterion(fake_high_resolution.to(self.device), high_resolution.to(self.device))
                #
                # generator_loss = adversarial_loss * self.adversarial_loss_factor + \
                #                  perceptual_loss * self.perceptual_loss_factor + \
                #                  content_loss * self.content_loss_factor

                # generator_loss.backward()
                # self.optimizer_generator.step()

                ##########################
                # training discriminator #
                ##########################

                # self.optimizer_discriminator.zero_grad()

                # score_real = self.discriminator(high_resolution.to(self.device))
                # score_fake = self.discriminator(fake_high_resolution.to(self.device).detach())
                # discriminator_rf = score_real - score_fake.mean()
                # discriminator_fr = score_fake - score_real.mean()
                #
                # adversarial_loss_rf = adversarial_criterion(discriminator_rf, real_labels)
                # adversarial_loss_fr = adversarial_criterion(discriminator_fr, fake_labels)
                # discriminator_loss = (adversarial_loss_fr + adversarial_loss_rf) / 2

                # discriminator_loss.backward()
                # self.optimizer_discriminator.step()
                #
                # self.lr_scheduler_generator.step()
                # self.lr_scheduler_discriminator.step()
                errlog_loss = open(self.logfile, 'a')
                # dem_loss = 0
                for j in range(self.batch_size):
                    high_res_fake_unnormalize = torch.FloatTensor(3, self.image_size, self.image_size)
                    high_res_fake_unnormalize.to(self.device)
                    high_res_fake_unnormalize[0:1, :, :] = fake_high_resolution[j]
                    high_res_fake_unnormalize[1:2, :, :] = fake_high_resolution[j]
                    high_res_fake_unnormalize[2:3, :, :] = fake_high_resolution[j]
                    high_res_fake_unnormalize = unnormalize(high_res_fake_unnormalize.data)
                    high_res_fake_unnormalize = high_res_fake_unnormalize * base_max_list[j]  # 还原的fake_dem
                    high_res_fake_unnormalize = torch.tensor(np.reshape(high_res_fake_unnormalize[0:1, :, :], (H, W)))
                    fake_dem[j] = high_res_fake_unnormalize

                    [maxdis, mindis] = getdis(original_dem[j], fake_dem[j])

                    errlog_loss.write(
                        '\r imageid: %d maxdis: %.4f mindis: %.4f' % (
                            random_ids[i * self.batch_size + j],
                            maxdis, mindis
                        ))
                    print(i * self.batch_size + j)
                errlog_loss.close()
                # output = [2091, 11, 3625, 3099, 4342]
                # for j in range(self.batch_size):
                #     if (output.__contains__(random_ids[i * self.batch_size + j])):
                #         # write_file('srgan_original-1.txt', torch.tensor(np.reshape(original_dem[j], (H, W))))
                #         write_file('esrgan_fake-1.txt', torch.tensor(np.reshape(fake_dem[j], (H, W))))
                #     temp_loss = RMSE(original_dem[j], fake_dem[j])
                #     dem_loss += temp_loss
                #     river_loss = torch.tensor(0)
                #     slope_loss = torch.tensor(0)
                #     aspect_loss = torch.tensor(0)
                #
                #     fake_river[j] = torch.tensor(accumation(high_res_fake_unnormalize))
                #     river_loss = RMSE(fake_river[j], high_river[j])
                #     fake_slope[j] = torch.tensor(slope(high_res_fake_unnormalize, 10))
                #     slope_loss = RMSE(fake_slope[j], high_slope[j])
                #     fake_aspect[j] = torch.tensor(aspect(high_res_fake_unnormalize, 10))
                #     aspect_loss = RMSE(fake_aspect[j], high_aspect[j])
                #
                #     errlog_loss.write(
                #         '\r imageid: %d demloss: %.4f riverloss: %.4f slopeloss: %.4f aspectloss: %.4f' % (
                #             random_ids[i * self.batch_size + j],
                #             temp_loss, river_loss, slope_loss, aspect_loss
                #         ))
                #     print(i * self.batch_size + j)
                #
                # dem_loss = dem_loss / self.batch_size
                # errlog_loss.close()

            # if step % 1000 == 0:
            #     print(f"[Epoch {epoch}/{self.num_epoch}] [Batch {step}/{total_step}] "
            #           f"[D loss {discriminator_loss.item():.4f}] [G loss {generator_loss.item():.4f}] "
            #           f"[adversarial loss {adversarial_loss.item() * self.adversarial_loss_factor:.4f}]"
            #           f"[perceptual loss {perceptual_loss.item() * self.perceptual_loss_factor:.4f}]"
            #           f"[content loss {content_loss.item() * self.content_loss_factor:.4f}]"
            #           f"")
            ######### Status and display #########
        #     sys.stdout.write(
        #         '\r[%d/%d][%d/%d] Discriminator_Loss: %.8f Generator_Loss (Content/Advers/demloss/total): %.4f/%.4f/%.4f/%.4f' % (
        #             epoch, self.num_epoch, i, batchSize_count,
        #             discriminator_loss.data, content_loss.data, adversarial_loss.data, generator_loss.data,
        #             dem_loss))
        #     if i % 2 == 0:
        #         errlog = open(self.logfile, 'a')
        #         errlog.write(
        #             '\r[%d/%d][%d/%d] Discriminator_Loss: %.8f Generator_Loss (Content/Advers/demloss/total): %.4f/%.4f/%.4f/%.4f' % (
        #                 epoch, self.num_epoch, i, batchSize_count,
        #                 discriminator_loss.data, content_loss.data, adversarial_loss.data, generator_loss.data,
        #                 dem_loss))
        #         errlog.close()
        #
        # sys.stdout.write(
        #     '\r[%d/%d][%d/%d] Discriminator_Loss: %.8f Generator_Loss (Content/Advers/demloss/total): %.4f/%.4f/%.4f/%.4f\n' % (
        #         epoch, self.num_epoch, i, batchSize_count,
        #         discriminator_loss.data, content_loss.data, adversarial_loss.data, generator_loss.data,
        #         dem_loss))
        #
        # torch.save(self.generator.state_dict(), os.path.join(self.checkpoint_dir, f"generator_{epoch}.pth"))
        # torch.save(self.discriminator.state_dict(), os.path.join(self.checkpoint_dir, f"discriminator_{epoch}.pth"))

    def build_model(self):
        self.generator = ESRGAN(1, 1, 64, scale_factor=self.scale_factor).to(self.device)
        self.discriminator = Discriminator().to(self.device)
        self.load_model()

    def load_model(self):
        print(f"[*] Load model from {self.checkpoint_dir}")
        if not os.path.exists(self.checkpoint_dir):
            self.makedirs = os.makedirs(self.checkpoint_dir)

        if not os.listdir(self.checkpoint_dir):
            print(f"[!] No checkpoint in {self.checkpoint_dir}")
            return

        generator = glob(os.path.join(self.checkpoint_dir, f'generator_{self.epoch - 1}.pth'))
        discriminator = glob(os.path.join(self.checkpoint_dir, f'discriminator_{self.epoch - 1}.pth'))

        if not generator:
            print(f"[!] No checkpoint in epoch {self.epoch - 1}")
            return

        self.generator.load_state_dict(torch.load(generator[0]))
        self.discriminator.load_state_dict(torch.load(discriminator[0]))
