# Third-party notices

The data-loading and augmentation code derives from [CellDiffusion](https://github.com/stegmaierj/DiffusionModelsForImageSynthesis), associated with Eschweiler et al., PLOS Computational Biology (2024), DOI: 10.1371/journal.pcbi.1011890. Apache-2.0; see [LICENSE](LICENSE). Original authorship headers are retained.

`models/module_PatchDiscriminator3D.py` adapts `NLayerDiscriminator` from [junyanz/pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) to 3D. The complete upstream license bundle is retained in [licenses/pytorch-CycleGAN-and-pix2pix-BSD.txt](licenses/pytorch-CycleGAN-and-pix2pix-BSD.txt); its top/pix2pix BSD notice applies to this adaptation.

`models/pixel_shuffle.py` is the project's Apache-2.0 parameter-free channel-to-space implementation.

External dependencies retain their respective licenses.
