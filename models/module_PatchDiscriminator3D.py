# -*- coding: utf-8 -*-
# Adapted from junyanz/pytorch-CycleGAN-and-pix2pix (BSD); see THIRD_PARTY_NOTICES.md.


import torch.nn as nn


class module_PatchDiscriminator3D(nn.Module):


    def __init__(self, in_channels, disc_feat_channels=64, n_disc_layers=3, layer_norm='instance', **kwargs):
        super(module_PatchDiscriminator3D, self).__init__()

        norm_methods = {
            'instance': nn.InstanceNorm3d,
            'batch': nn.BatchNorm3d,
            'none': nn.Identity,
            }
        norm_layer = norm_methods.get(layer_norm, nn.InstanceNorm3d)

        kw, padw = 4, 1
        ndf = disc_feat_channels


        sequence = [
            nn.Conv3d(in_channels, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, inplace=True),
            ]


        nf_mult = 1
        for n in range(1, n_disc_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv3d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, inplace=True),
                ]


        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_disc_layers, 8)
        sequence += [
            nn.Conv3d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, inplace=True),
            ]


        sequence += [nn.Conv3d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]

        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        return self.model(x)
