#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"Apply a GAN to image patches."


import os
import numpy as np
import torch
import csv
from skimage import io
from scipy.ndimage import gaussian_filter
from argparse import ArgumentParser

from dataloader.h5_dataloader import MeristemH5Tiler as Tiler
from utils.utils import print_timestamp

from models.GANModel3D import GANModel3D

SEED = 1337
torch.manual_seed(SEED)
np.random.seed(SEED)


def main(hparams):


    if not isinstance(hparams.overlap, (tuple, list)):
        hparams.overlap = (hparams.overlap,) * len(hparams.patch_size)
    if not isinstance(hparams.crop, (tuple, list)):
        hparams.crop = (hparams.crop,) * len(hparams.patch_size)
    assert all([p - 2 * o - 2 * c > 0 for p, o, c in zip(hparams.patch_size, hparams.overlap, hparams.crop)]), \
        'Invalid combination of patch size, overlap and crop size.'


    model = GANModel3D.load_from_checkpoint(hparams.ckpt_path)
    model = model.cuda()
    model.eval()

    hparams.out_channels = model.hparams.out_channels
    print('Loaded GANModel3D from {0} (in_channels={1}, out_channels={2}).'.format(
        hparams.ckpt_path, model.hparams.in_channels, model.hparams.out_channels))


    tiler = Tiler(hparams.test_list, no_mask=hparams.input_batch == 'image', no_img=hparams.input_batch == 'mask',
                  boundary_handling='none', reduce_dim='2d' in hparams.pipeline.lower(), **vars(hparams))
    fading_map = tiler.get_fading_map()
    fading_map = np.repeat(fading_map[np.newaxis, ...], hparams.out_channels, axis=0)


    os.makedirs(hparams.output_path, exist_ok=True)
    file_checklist = []


    if hparams.num_files is None or hparams.num_files < 0:
        hparams.num_files = len(tiler.data_list)
    else:
        hparams.num_files = np.minimum(len(tiler.data_list), hparams.num_files)

    key = 0 if hparams.input_batch == 'image' else 1

    with torch.no_grad():

        for image_idx in range(hparams.num_files):


            if os.path.isfile(os.path.join(hparams.output_path, 'tmp_file_checklist.csv')):
                file_checklist = []
                with open(os.path.join(hparams.output_path, 'tmp_file_checklist.csv'), 'r') as f:
                    reader = csv.reader(f, delimiter=';')
                    for row in reader:
                        if not len(row) == 0:
                            file_checklist.append(row[0])


            if not any([f == tiler.data_list[image_idx][key] for f in file_checklist]):

                print_timestamp('_' * 20)
                print_timestamp('Processing file {0}', [tiler.data_list[image_idx][key]])


                tiler.set_data_idx(image_idx)


                working_size = tuple(np.max(np.array(tiler.locations), axis=0) - np.min(np.array(tiler.locations), axis=0) + np.array(hparams.patch_size))


                predicted_img = np.full((hparams.out_channels,) + working_size, 0, dtype=np.float32)
                norm_map = np.full((hparams.out_channels,) + working_size, 0, dtype=np.float32)

                for patch_idx in range(tiler.__len__()):

                    print_timestamp('Generating patch {0}/{1}...', (patch_idx + 1, tiler.__len__()))


                    sample = tiler.__getitem__(patch_idx)


                    if hparams.blur_sigma > 0:
                        for ndim in range(sample[hparams.input_batch].shape[0] - 1):
                            sample[hparams.input_batch][ndim, ...] = gaussian_filter(sample[hparams.input_batch][ndim, ...], hparams.blur_sigma, order=0)

                    cond = torch.from_numpy(sample[hparams.input_batch][np.newaxis, ...]).cuda().float()


                    fake = model.generator(cond)

                    pred_patch = fake.cpu().data.numpy()[0]
                    pred_patch = np.clip(pred_patch, hparams.clip[0], hparams.clip[1])


                    slicing = tuple(map(slice, (0,) + tuple(tiler.patch_start + tiler.global_crop_before),
                                        (hparams.out_channels,) + tuple(tiler.patch_end + tiler.global_crop_before)))


                    predicted_img[slicing] = predicted_img[slicing] + pred_patch * fading_map
                    norm_map[slicing] = norm_map[slicing] + fading_map


                norm_map = np.clip(norm_map, 1e-5, np.inf)
                predicted_img = predicted_img / norm_map


                slicing = tuple(map(slice, (0,) + tuple(tiler.global_crop_before),
                                    (hparams.out_channels,) + tuple(np.array(predicted_img.shape[1:]) + np.array(tiler.global_crop_after))))
                predicted_img = predicted_img[slicing]


                predicted_img = np.transpose(predicted_img, (1, 2, 3, 0))
                predicted_img = predicted_img.astype(np.float32)
                if hparams.out_channels > 1:
                    for channel in range(hparams.out_channels):
                        io.imsave(os.path.join(hparams.output_path, 'pred_' + str(channel) + '_' + os.path.split(tiler.data_list[image_idx][key])[-1][:-3] + '.tif'), predicted_img[..., channel])
                else:
                    io.imsave(os.path.join(hparams.output_path, 'pred_' + os.path.split(tiler.data_list[image_idx][key])[-1][:-3] + '.tif'), predicted_img[..., 0])


                file_checklist.append(tiler.data_list[image_idx][key])
                with open(os.path.join(hparams.output_path, 'tmp_file_checklist.csv'), 'w') as f:
                    writer = csv.writer(f, delimiter=';')
                    for check_file in file_checklist:
                        writer.writerow([check_file])

            else:
                print_timestamp('_' * 20)
                ([tiler.data_list[image_idx][key]],)


        if os.path.isfile(os.path.join(hparams.output_path, 'tmp_file_checklist.csv')):
            os.remove(os.path.join(hparams.output_path, 'tmp_file_checklist.csv'))


if __name__ == '__main__':


    parent_parser = ArgumentParser(add_help=False)

    parent_parser.add_argument('--output_path', type=str, default=r'results/experiment1', help="Output path.")
    parent_parser.add_argument('--ckpt_path', type=str, default=r'results/experiment1/checkpoint.ckpt', help="Ckpt path.")
    parent_parser.add_argument('--gpus', type=int, default=1, help="Gpus.")
    parent_parser.add_argument('--overlap', type=int, default=(0, 0, 0), help="Overlap.", nargs='+')
    parent_parser.add_argument('--crop', type=int, default=(0, 0, 0), help="Crop.", nargs='+')
    parent_parser.add_argument('--input_batch', type=str, default='image', help="Input batch.")
    parent_parser.add_argument('--clip', type=float, default=(-1.0, 1.0), help="Clip.", nargs='+')
    parent_parser.add_argument('--num_files', type=int, default=1, help="Num files.")
    parent_parser.add_argument('--blur_sigma', type=int, default=0, help="Blur sigma.")
    parent_parser.add_argument('--pipeline', type=str, default='GANModel3D', help="Pipeline.")

    parent_args = parent_parser.parse_known_args()[0]


    if parent_args.pipeline.lower() == 'ganmodel3d':
        from models.GANModel3D import GANModel3D as network
    else:
        raise ValueError('Unknown pipeline "{0}".'.format(parent_args.pipeline))


    parser = network.add_model_specific_args(parent_parser)
    hyperparams = parser.parse_args()


    main(hyperparams)
