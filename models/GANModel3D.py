# -*- coding: utf-8 -*-


import json
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
import torchvision

from argparse import ArgumentParser, Namespace
from torch.utils.data import DataLoader
from dataloader.h5_dataloader import MeristemH5Dataset


class GANModel3D(pl.LightningModule):

    def __init__(self, hparams):
        super(GANModel3D, self).__init__()

        if type(hparams) is dict:
            hparams = Namespace(**hparams)
        self.save_hyperparameters(hparams)
        self.augmentation_dict = {}


        self.automatic_optimization = False


        cond_channels = self.hparams.in_channels - self.hparams.out_channels
        assert cond_channels >= 1, \
            'in_channels ({0}) must exceed out_channels ({1}); the conditioning needs at least one channel.'\
            .format(self.hparams.in_channels, self.hparams.out_channels)


        if self.hparams.backbone.lower() in ('unet3d_pixelshuffle', 'unet3d_pixelshuffle_inject'):
            from models.module_UNet3D_pixelshuffle import module_UNet3D_pixelshuffle as generator
        else:
            raise ValueError('Unknown generator backbone {0}!'.format(self.hparams.backbone))

        self.generator = generator(patch_size=self.hparams.patch_size, in_channels=cond_channels,
                                   out_channels=self.hparams.out_channels, feat_channels=self.hparams.feat_channels,
                                   out_activation=self.hparams.out_activation, layer_norm=self.hparams.layer_norm)


        from models.module_PatchDiscriminator3D import module_PatchDiscriminator3D as discriminator
        self.discriminator = discriminator(in_channels=self.hparams.in_channels,
                                           disc_feat_channels=self.hparams.disc_feat_channels,
                                           n_disc_layers=self.hparams.n_disc_layers,
                                           layer_norm=self.hparams.layer_norm)


        self.last_imgs = None


    def forward(self, cond):
        return self.generator(cond)

    def _adv_loss(self, pred, target_is_real):

        target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
        if self.hparams.gan_mode.lower() == 'vanilla':
            return F.binary_cross_entropy_with_logits(pred, target)

        return F.mse_loss(pred, target)

    def _split(self, imgs):

        oc = self.hparams.out_channels
        return imgs[:, :oc, ...], imgs[:, oc:, ...]


    def training_step(self, batch, batch_idx):

        opt_g, opt_d = self.optimizers()

        imgs = batch['image'].float()
        real, cond = self._split(imgs)
        self.last_imgs = imgs


        self.toggle_optimizer(opt_d)
        fake = self.generator(cond)
        d_real = self.discriminator(torch.cat((cond, real), dim=1))
        d_fake = self.discriminator(torch.cat((cond, fake.detach()), dim=1))
        loss_d = 0.5 * (self._adv_loss(d_real, True) + self._adv_loss(d_fake, False))
        opt_d.zero_grad()
        self.manual_backward(loss_d)
        opt_d.step()
        self.untoggle_optimizer(opt_d)


        self.toggle_optimizer(opt_g)
        fake = self.generator(cond)
        d_fake_for_g = self.discriminator(torch.cat((cond, fake), dim=1))
        loss_g_adv = self._adv_loss(d_fake_for_g, True)
        loss_g_l1 = F.l1_loss(fake, real) * self.hparams.lambda_l1
        loss_g = loss_g_adv + loss_g_l1
        opt_g.zero_grad()
        self.manual_backward(loss_g)
        opt_g.step()
        self.untoggle_optimizer(opt_g)


        self.log_dict({'loss_d': loss_d, 'loss_g': loss_g, 'loss_g_adv': loss_g_adv, 'loss_g_l1': loss_g_l1},
                      prog_bar=True, on_step=True, on_epoch=True)
        self.logger.experiment.add_scalar('loss_d', loss_d, self.current_epoch)
        self.logger.experiment.add_scalar('loss_g', loss_g, self.current_epoch)
        self.logger.experiment.add_scalar('loss_g_adv', loss_g_adv, self.current_epoch)
        self.logger.experiment.add_scalar('loss_g_l1', loss_g_l1, self.current_epoch)

    def on_train_epoch_end(self):
        if self.last_imgs is None:
            return
        with torch.no_grad():
            real, cond = self._split(self.last_imgs)
            fake = self.generator(cond)
            z = int(self.hparams.patch_size[0] // 2)
            self.logger.experiment.add_image('generated', torchvision.utils.make_grid(fake[..., z, :, :]), self.current_epoch)
            self.logger.experiment.add_image('real', torchvision.utils.make_grid(real[..., z, :, :]), self.current_epoch)


    def validation_step(self, batch, batch_idx):
        imgs = batch['image'].float()
        real, cond = self._split(imgs)
        fake = self.generator(cond)
        return {'val_loss': F.l1_loss(fake, real)}

    def test_step(self, batch, batch_idx):
        imgs = batch['image'].float()
        real, cond = self._split(imgs)
        fake = self.generator(cond)
        return {'test_loss': F.l1_loss(fake, real)}


    def configure_optimizers(self):


        opt_g = torch.optim.RAdam(self.generator.parameters(), lr=self.hparams.learning_rate)
        opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=self.hparams.learning_rate, betas=(0.5, 0.999))
        return [opt_g, opt_d], []


    def train_dataloader(self):
        if self.hparams.train_list is None:
            return None
        dataset = MeristemH5Dataset(self.hparams.train_list, self.hparams.data_root, patch_size=self.hparams.patch_size,
                                    image_groups=self.hparams.image_groups, mask_groups=self.hparams.mask_groups, reduce_dim=False,
                                    augmentation_dict=self.augmentation_dict, samples_per_epoch=self.hparams.samples_per_epoch,
                                    data_norm=self.hparams.data_norm, no_mask=True, boundary_handling='none',
                                    image_noise_channel=self.hparams.image_noise_channel, mask_noise_channel=self.hparams.mask_noise_channel,
                                    noise_type=self.hparams.noise_type)
        return DataLoader(dataset, batch_size=self.hparams.batch_size, shuffle=True, drop_last=True)

    def test_dataloader(self):
        if self.hparams.test_list is None:
            return None
        dataset = MeristemH5Dataset(self.hparams.test_list, self.hparams.data_root, patch_size=self.hparams.patch_size, reduce_dim=False,
                                    image_groups=self.hparams.image_groups, mask_groups=self.hparams.mask_groups, augmentation_dict={},
                                    data_norm=self.hparams.data_norm, no_mask=True, boundary_handling='none',
                                    image_noise_channel=self.hparams.image_noise_channel, mask_noise_channel=self.hparams.mask_noise_channel,
                                    noise_type=self.hparams.noise_type)
        return DataLoader(dataset, batch_size=self.hparams.batch_size)

    def val_dataloader(self):
        if self.hparams.val_list is None:
            return None
        dataset = MeristemH5Dataset(self.hparams.val_list, self.hparams.data_root, patch_size=self.hparams.patch_size, reduce_dim=False,
                                    image_groups=self.hparams.image_groups, mask_groups=self.hparams.mask_groups, augmentation_dict={},
                                    data_norm=self.hparams.data_norm, no_mask=True, boundary_handling='none',
                                    image_noise_channel=self.hparams.image_noise_channel, mask_noise_channel=self.hparams.mask_noise_channel,
                                    noise_type=self.hparams.noise_type)
        return DataLoader(dataset, batch_size=self.hparams.batch_size)


    def set_augmentations(self, augmentation_dict_file):
        if augmentation_dict_file is not None:
            self.augmentation_dict = json.load(open(augmentation_dict_file))

    def load_pretrained(self, pretrained_file, strict=False, verbose=True):

        if isinstance(pretrained_file, (list, tuple)):
            pretrained_file = pretrained_file[0]
        state_dict = torch.load(pretrained_file, map_location='cpu')
        state_dict = state_dict.get('state_dict', state_dict)
        gen_state = {k[len('generator.'):]: v for k, v in state_dict.items() if k.startswith('generator.')}
        if len(gen_state) == 0:
            if verbose:
                (pretrained_file,)
            return
        missing, unexpected = self.generator.load_state_dict(gen_state, strict=strict)
        if verbose:
            (pretrained_file, len(missing), len(unexpected))

    @staticmethod
    def add_model_specific_args(parent_parser):

        parser = ArgumentParser(parents=[parent_parser])


        parser.add_argument('--backbone', default='UNet3D_PixelShuffle', type=str, help="Backbone.")
        parser.add_argument('--in_channels', default=3, type=int, help="In channels.")
        parser.add_argument('--out_channels', default=1, type=int, help="Out channels.")
        parser.add_argument('--feat_channels', default=16, type=int)
        parser.add_argument('--patch_size', default=(32, 128, 128), type=int, nargs='+')
        parser.add_argument('--layer_norm', default='instance', type=str)
        parser.add_argument('--out_activation', default='tanh', type=str, help="Out activation.")


        parser.add_argument('--gan_mode', default='lsgan', type=str, help="Gan mode.")
        parser.add_argument('--lambda_l1', default=100.0, type=float, help="Lambda l1.")
        parser.add_argument('--n_disc_layers', default=3, type=int, help="N disc layers.")
        parser.add_argument('--disc_feat_channels', default=64, type=int, help="Disc feat channels.")


        parser.add_argument('--data_norm', default='minmax_shifted', type=str)
        parser.add_argument('--data_root', default='../data_samples', type=str)
        parser.add_argument('--train_list', default='../data_samples/image_files_3D.csv', type=str)
        parser.add_argument('--test_list', default='../data_samples/image_files_3D.csv', type=str)
        parser.add_argument('--val_list', default='../data_samples/image_files_3D.csv', type=str)
        parser.add_argument('--image_groups', default=('data/image', 'data/mask'), type=str, nargs='+')
        parser.add_argument('--mask_groups', default=('data/image',), type=str, nargs='+')
        parser.add_argument('--image_noise_channel', default=-1, type=int)
        parser.add_argument('--mask_noise_channel', default=-1, type=int)
        parser.add_argument('--noise_type', default='gaussian', type=str)


        parser.add_argument('--samples_per_epoch', default=-1, type=int)
        parser.add_argument('--batch_size', default=1, type=int)
        parser.add_argument('--learning_rate', default=0.001, type=float)

        return parser
