# GAN image synthesis

Train and apply a 3D sketch-conditioned GAN.

```bash
python -m pip install -r requirements.txt
python train_script_multiple_gpu.py --help
python apply_script_gan.py --help
```

Supply HDF5 roots and semicolon-delimited CSV lists through the dataloader arguments. Training uses microscopy, sketch, and noise channels; application uses sketch and noise. Set checkpoint and output paths for TIFF generation.

[Apache-2.0 license](LICENSE) · [Attribution](THIRD_PARTY_NOTICES.md) · [Citation](CITATION.cff)
