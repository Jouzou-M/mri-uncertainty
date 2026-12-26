# Does an MRI model know when it is wrong?

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/mri-figure-dark.svg"><img src="docs/mri-figure-light.svg" width="620" alt="From the scans it trained on to the hardest ones, the model becomes 24% more sure while image quality falls 9%"></picture>
</p>

<sub>How sure it is: 1 divided by its mean uncertainty. Image quality: SSIM. Both start at 100% at 4x, the level it trained on; the other points are 6x and 8x.</sub>

**Uncertainty-aware MRI reconstruction with MC Dropout.** Individual project for Trustworthy AI in Medical Imaging, MSc AI, Imperial College London (April 2026).

MRI scans are slow. A neural network can rebuild a full image from a quarter of the measurements, but it gives no warning when it gets something wrong. This project asks whether it can.

## What I did

- Trained a U-Net (7.77M parameters) on the fastMRI knee dataset, rebuilding images from 25% of the measurements (4x acceleration). Patients never appear in more than one of the training, validation and test sets.
- Used **MC Dropout**: run the same scan through the network 20 times with parts of it randomly switched off. Where the 20 answers disagree, the model is unsure.
- Compared that uncertainty with the real error, pixel by pixel.
- Then tested the same model on scans that were easier (2x) and harder (6x, 8x) than its training data.

## What I found

| Acceleration | PSNR (dB) | SSIM | Mean uncertainty | Correlation with error |
|---|---:|---:|---:|---:|
| 2x | 30.52 | 0.861 | 0.00314 | 0.566 |
| **4x (trained on this)** | 31.23 | 0.797 | 0.00239 | 0.318 |
| 6x | 29.97 | 0.752 | 0.00208 | 0.328 |
| 8x | 29.17 | 0.723 | 0.00192 | 0.319 |

PSNR and SSIM measure image quality; higher is better.

![Quality falls while the model grows more confident](figures/acceleration.png)

1. **The uncertainty is useful.** It is higher where the image is wrong (Pearson r = 0.336 on the test set), mostly at the edges of tissue and in fine detail.
2. **It misses the dangerous case.** From 4x to 8x the images get worse while the model gets *more* confident. A blurrier input leaves less for the 20 passes to disagree about, so the model is confidently wrong.

So MC Dropout alone is not a safety check. A trustworthy system also needs a way to notice that a scan is unlike its training data, and a check against the raw measurements.

## Limits

Single-coil data, 1,500 training slices, one architecture, and no formal calibration test. A correlation of 0.336 means uncertainty explains only about 11% of the variation in error.

## Run it

```bash
pip install torch numpy h5py scipy matplotlib
python experiment.py --data_dir singlecoil_val --epochs 35 --max_train_slices 1500 --max_test_slices 516
```

`experiment.py` trains the model and makes every figure. The scans are not included, and neither are pictures made from them, because the data agreement doesn't allow sharing them: request the single-coil knee validation set from [fastmri.med.nyu.edu](https://fastmri.med.nyu.edu/).

Data: NYU fastMRI. Knoll et al., *fastMRI: A publicly available raw k-space and DICOM dataset of knee images for accelerated MR image reconstruction using machine learning*, Radiology: Artificial Intelligence, 2020 ([doi:10.1148/ryai.2020190007](https://doi.org/10.1148/ryai.2020190007)), and Zbontar et al., *fastMRI: An open dataset and benchmarks for accelerated MRI*, arXiv:1811.08839.
