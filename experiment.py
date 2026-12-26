"""
MC Dropout Uncertainty Quantification for MRI Reconstruction
Trustworthy AI in Medical Imaging — Individual Mini-project
"""

import os
import sys
import glob
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import argparse
import time

# ============================================================
# CONFIG
# ============================================================
PYTHON = sys.executable
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

print(f"Using device: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ============================================================
# 1. DATA PIPELINE
# ============================================================

def create_cartesian_mask(shape, acceleration, center_fraction=0.08):
    """Create a 1D Cartesian undersampling mask for k-space."""
    num_cols = shape[-1]
    num_low_freqs = int(round(num_cols * center_fraction))

    mask = np.zeros(num_cols, dtype=np.float32)

    # Always keep center (low-frequency) lines
    center_start = (num_cols - num_low_freqs) // 2
    mask[center_start:center_start + num_low_freqs] = 1.0

    # Randomly sample remaining lines to achieve target acceleration
    num_target = int(round(num_cols / acceleration))
    num_remaining = num_target - num_low_freqs
    if num_remaining > 0:
        available = np.where(mask == 0)[0]
        chosen = np.random.choice(available, size=min(num_remaining, len(available)), replace=False)
        mask[chosen] = 1.0

    # Reshape to 2D: (1, num_cols) for broadcasting
    mask = mask.reshape(1, num_cols)
    return mask


def image_to_kspace(image):
    """FFT: image domain -> k-space (complex)."""
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image)))


def kspace_to_image(kspace):
    """IFFT: k-space -> image domain."""
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace)))


def undersample_kspace(kspace, mask):
    """Apply undersampling mask to k-space."""
    return kspace * mask


def get_volume_split(data_dir, train_frac=0.8, val_frac=0.1, seed=42):
    """Split h5 files at the VOLUME (patient) level to prevent data leakage."""
    h5_files = sorted(glob.glob(os.path.join(data_dir, '*.h5')))
    rng = np.random.RandomState(seed)
    rng.shuffle(h5_files)

    n = len(h5_files)
    n_train = int(train_frac * n)
    n_val = int(val_frac * n)

    train_files = h5_files[:n_train]
    val_files = h5_files[n_train:n_train + n_val]
    test_files = h5_files[n_train + n_val:]

    print(f"Volume-level split: {len(train_files)} train, {len(val_files)} val, "
          f"{len(test_files)} test volumes (from {n} total)")
    return train_files, val_files, test_files


class FastMRIDataset(Dataset):
    """Dataset for FastMRI single-coil knee data."""

    def __init__(self, h5_files, acceleration=4, center_fraction=0.08,
                 max_slices=None, deterministic_mask=False):
        self.acceleration = acceleration
        self.center_fraction = center_fraction
        self.deterministic_mask = deterministic_mask

        if isinstance(h5_files, str):
            # Legacy: treat as directory
            h5_files = sorted(glob.glob(os.path.join(h5_files, '*.h5')))

        self.examples = []

        if len(h5_files) == 0:
            raise RuntimeError("No .h5 files provided")

        for h5_path in h5_files:
            with h5py.File(h5_path, 'r') as f:
                if 'reconstruction_rss' in f:
                    num_slices = f['reconstruction_rss'].shape[0]
                    gt_key = 'reconstruction_rss'
                elif 'reconstruction_esc' in f:
                    num_slices = f['reconstruction_esc'].shape[0]
                    gt_key = 'reconstruction_esc'
                else:
                    num_slices = f['kspace'].shape[0]
                    gt_key = None

                # Skip edge slices (often empty/noisy)
                start = num_slices // 6
                end = num_slices - num_slices // 6
                for s in range(start, end):
                    self.examples.append((h5_path, s, gt_key))

            if max_slices and len(self.examples) >= max_slices:
                self.examples = self.examples[:max_slices]
                break

        print(f"  Dataset: {len(h5_files)} volumes, {len(self.examples)} slices, "
              f"{acceleration}x accel, deterministic={deterministic_mask}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        h5_path, slice_idx, gt_key = self.examples[idx]

        with h5py.File(h5_path, 'r') as f:
            if gt_key:
                target = f[gt_key][slice_idx]
            else:
                kspace = f['kspace'][slice_idx]
                target = np.abs(kspace_to_image(kspace))

        # Normalize to [0, 1]
        target = target.astype(np.float32)
        if target.max() > 0:
            target = target / target.max()

        # Resize to 320x320 if needed
        if target.shape != (320, 320):
            target = _resize_image(target, (320, 320))

        # Create k-space from ground truth
        kspace_full = image_to_kspace(target)

        # Create undersampling mask — deterministic at test time for reproducibility
        if self.deterministic_mask:
            rng_state = np.random.get_state()
            np.random.seed(idx + 12345)
        mask = create_cartesian_mask(target.shape, self.acceleration, self.center_fraction)
        if self.deterministic_mask:
            np.random.set_state(rng_state)

        kspace_under = undersample_kspace(kspace_full, mask)

        # Zero-filled reconstruction (input to network)
        zf_recon = np.abs(kspace_to_image(kspace_under)).astype(np.float32)

        # Convert to tensors: (1, H, W)
        zf_tensor = torch.from_numpy(zf_recon).unsqueeze(0)
        target_tensor = torch.from_numpy(target).unsqueeze(0)

        return zf_tensor, target_tensor


def _resize_image(image, target_size):
    """Simple center-crop or pad to target size."""
    h, w = image.shape
    th, tw = target_size

    # Center crop if larger
    if h > th:
        start = (h - th) // 2
        image = image[start:start+th, :]
    if w > tw:
        start = (w - tw) // 2
        image = image[:, start:start+tw]

    # Pad if smaller
    h, w = image.shape
    if h < th or w < tw:
        pad_h = max(0, th - h)
        pad_w = max(0, tw - w)
        image = np.pad(image, ((pad_h//2, pad_h - pad_h//2), (pad_w//2, pad_w - pad_w//2)))

    return image


# ============================================================
# 2. U-NET WITH DROPOUT
# ============================================================

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout_p=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.dropout = nn.Dropout2d(p=dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        return x


class UNetMCDropout(nn.Module):
    """U-Net with Dropout for MC Dropout uncertainty estimation."""

    def __init__(self, in_ch=1, out_ch=1, base_filters=32, dropout_p=0.15):
        super().__init__()
        bf = base_filters

        # Encoder
        self.enc1 = ConvBlock(in_ch, bf)
        self.enc2 = ConvBlock(bf, bf*2)
        self.enc3 = ConvBlock(bf*2, bf*4)
        self.enc4 = ConvBlock(bf*4, bf*8)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck (with dropout)
        self.bottleneck = ConvBlock(bf*8, bf*16, dropout_p=dropout_p)

        # Decoder (with dropout)
        self.up4 = nn.ConvTranspose2d(bf*16, bf*8, 2, stride=2)
        self.dec4 = ConvBlock(bf*16, bf*8, dropout_p=dropout_p)

        self.up3 = nn.ConvTranspose2d(bf*8, bf*4, 2, stride=2)
        self.dec3 = ConvBlock(bf*8, bf*4, dropout_p=dropout_p)

        self.up2 = nn.ConvTranspose2d(bf*4, bf*2, 2, stride=2)
        self.dec2 = ConvBlock(bf*4, bf*2, dropout_p=dropout_p)

        self.up1 = nn.ConvTranspose2d(bf*2, bf, 2, stride=2)
        self.dec1 = ConvBlock(bf*2, bf)

        self.final = nn.Conv2d(bf, out_ch, 1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.final(d1)


def enable_mc_dropout(model):
    """Enable dropout at test time while keeping BN in eval mode."""
    model.eval()  # Set everything to eval (freezes BN)
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d)):
            module.train()  # Re-enable dropout


# ============================================================
# 3. METRICS
# ============================================================

def compute_psnr(pred, target):
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * np.log10(1.0 / mse)


def compute_ssim(pred, target, win_size=7):
    """Simplified SSIM computation."""
    from scipy.ndimage import uniform_filter
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu_pred = uniform_filter(pred, size=win_size)
    mu_target = uniform_filter(target, size=win_size)

    sigma_pred_sq = uniform_filter(pred ** 2, size=win_size) - mu_pred ** 2
    sigma_target_sq = uniform_filter(target ** 2, size=win_size) - mu_target ** 2
    sigma_pred_target = uniform_filter(pred * target, size=win_size) - mu_pred * mu_target

    ssim_map = ((2 * mu_pred * mu_target + C1) * (2 * sigma_pred_target + C2)) / \
               ((mu_pred ** 2 + mu_target ** 2 + C1) * (sigma_pred_sq + sigma_target_sq + C2))

    return float(np.mean(ssim_map))


# ============================================================
# 4. TRAINING
# ============================================================

def train_model(model, train_loader, val_loader, num_epochs=40, lr=1e-3,
                save_dir='checkpoints'):
    os.makedirs(save_dir, exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.L1Loss()

    best_val_psnr = 0
    history = {'train_loss': [], 'val_psnr': [], 'val_ssim': []}

    for epoch in range(num_epochs):
        # Train
        model.train()
        epoch_loss = 0
        for batch_idx, (zf, target) in enumerate(train_loader):
            zf, target = zf.to(DEVICE), target.to(DEVICE)
            pred = model(zf)
            loss = criterion(pred, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= len(train_loader)
        history['train_loss'].append(epoch_loss)

        # Validate
        model.eval()
        val_psnrs, val_ssims = [], []
        with torch.no_grad():
            for zf, target in val_loader:
                zf, target = zf.to(DEVICE), target.to(DEVICE)
                pred = model(zf)

                pred_np = pred.cpu().numpy()
                target_np = target.cpu().numpy()
                for i in range(pred_np.shape[0]):
                    p = np.clip(pred_np[i, 0], 0, 1)
                    t = target_np[i, 0]
                    val_psnrs.append(compute_psnr(p, t))
                    val_ssims.append(compute_ssim(p, t))

        mean_psnr = np.mean(val_psnrs)
        mean_ssim = np.mean(val_ssims)
        history['val_psnr'].append(mean_psnr)
        history['val_ssim'].append(mean_ssim)
        scheduler.step(-mean_psnr)

        # DEBUG CHECK: Print every 5 epochs + first epoch
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch == num_epochs - 1:
            print(f"Epoch {epoch+1}/{num_epochs} | Loss: {epoch_loss:.5f} | "
                  f"Val PSNR: {mean_psnr:.2f} dB | Val SSIM: {mean_ssim:.4f}")

        # DEBUG CHECK: Visualise first epoch predictions
        if epoch == 0:
            _debug_visualise_predictions(model, val_loader, save_dir, 'epoch1')

        # Save best
        if mean_psnr > best_val_psnr:
            best_val_psnr = mean_psnr
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_model.pth'))

    print(f"\nBest Val PSNR: {best_val_psnr:.2f} dB")
    _debug_visualise_predictions(model, val_loader, save_dir, 'final')

    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history['train_loss']); ax1.set_title('Training Loss'); ax1.set_xlabel('Epoch')
    ax2.plot(history['val_psnr']); ax2.set_title('Val PSNR (dB)'); ax2.set_xlabel('Epoch')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150)
    plt.close()

    return history


def _debug_visualise_predictions(model, loader, save_dir, tag):
    """Save a debug visualization of model predictions vs targets."""
    model.eval()
    with torch.no_grad():
        zf, target = next(iter(loader))
        zf, target = zf.to(DEVICE), target.to(DEVICE)
        pred = model(zf)

    n = min(4, zf.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(12, 4*n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i in range(n):
        axes[i, 0].imshow(zf[i, 0].cpu(), cmap='gray'); axes[i, 0].set_title('Zero-filled Input')
        axes[i, 1].imshow(np.clip(pred[i, 0].cpu().numpy(), 0, 1), cmap='gray'); axes[i, 1].set_title('Prediction')
        axes[i, 2].imshow(target[i, 0].cpu(), cmap='gray'); axes[i, 2].set_title('Ground Truth')
        for ax in axes[i]: ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'debug_predictions_{tag}.png'), dpi=150)
    plt.close()
    print(f"  [DEBUG] Saved prediction visualization: debug_predictions_{tag}.png")


# ============================================================
# 5. MC DROPOUT INFERENCE
# ============================================================

def mc_dropout_inference(model, inputs, T=20):
    """
    Run T forward passes with dropout enabled.
    Returns: mean prediction, uncertainty (std), all predictions
    """
    enable_mc_dropout(model)

    predictions = []
    for t in range(T):
        with torch.no_grad():
            pred = model(inputs)
        predictions.append(pred.cpu().numpy())

    predictions = np.stack(predictions, axis=0)  # (T, B, 1, H, W)

    mc_mean = np.mean(predictions, axis=0)      # (B, 1, H, W)
    mc_std = np.std(predictions, axis=0)         # (B, 1, H, W) — uncertainty

    return mc_mean, mc_std, predictions


def run_mc_dropout_experiment(model, test_loader, save_dir='results', T=20):
    """Core experiment: MC Dropout uncertainty quantification."""
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"MC DROPOUT EXPERIMENT (T={T} forward passes)")
    print(f"{'='*60}")

    # DEBUG CHECK: verify dropout is active
    enable_mc_dropout(model)
    with torch.no_grad():
        test_input = next(iter(test_loader))[0][:1].to(DEVICE)
        out1 = model(test_input).cpu().numpy()
        out2 = model(test_input).cpu().numpy()
        diff = np.mean(np.abs(out1 - out2))
        print(f"[DEBUG] Dropout active check — mean diff between 2 passes: {diff:.6f}")
        if diff < 1e-8:
            print("[WARNING] Dropout may not be active! Outputs are identical.")
        else:
            print("[OK] Dropout is active — outputs differ between passes.")

    all_psnrs, all_ssims, all_correlations = [], [], []

    # Collect results on test set
    for batch_idx, (zf, target) in enumerate(test_loader):
        zf = zf.to(DEVICE)
        mc_mean, mc_std, _ = mc_dropout_inference(model, zf, T=T)
        target_np = target.numpy()

        for i in range(zf.shape[0]):
            pred = np.clip(mc_mean[i, 0], 0, 1)
            gt = target_np[i, 0]
            unc = mc_std[i, 0]
            error = np.abs(pred - gt)

            psnr = compute_psnr(pred, gt)
            ssim = compute_ssim(pred, gt)

            # Pixel-wise correlation between uncertainty and error
            corr_pearson, _ = stats.pearsonr(unc.flatten(), error.flatten())
            corr_spearman, _ = stats.spearmanr(unc.flatten(), error.flatten())

            all_psnrs.append(psnr)
            all_ssims.append(ssim)
            all_correlations.append((corr_pearson, corr_spearman))

    mean_psnr = np.mean(all_psnrs)
    mean_ssim = np.mean(all_ssims)
    mean_pearson = np.mean([c[0] for c in all_correlations])
    mean_spearman = np.mean([c[1] for c in all_correlations])

    accel = getattr(test_loader.dataset, 'acceleration', '?')
    print(f"\nResults (acceleration = {accel}x):")
    print(f"  PSNR:  {mean_psnr:.2f} dB")
    print(f"  SSIM:  {mean_ssim:.4f}")
    print(f"  Pearson correlation (uncertainty vs error):  {mean_pearson:.4f}")
    print(f"  Spearman correlation (uncertainty vs error): {mean_spearman:.4f}")

    # DEBUG CHECK
    if mean_pearson < 0.1:
        print("[WARNING] Low correlation — try increasing dropout rate")
    else:
        print(f"[OK] Positive correlation ({mean_pearson:.3f}) — uncertainty tracks error")

    # Generate main figure: 3-4 test samples
    _generate_main_figure(model, test_loader, save_dir, T=T)

    return {
        'psnr': mean_psnr, 'ssim': mean_ssim,
        'pearson': mean_pearson, 'spearman': mean_spearman
    }


def _generate_main_figure(model, test_loader, save_dir, T=20, num_samples=3):
    """Generate the main MC Dropout figure for the paper."""
    enable_mc_dropout(model)

    zf_batch, target_batch = next(iter(test_loader))
    n = min(num_samples, zf_batch.shape[0])

    fig, axes = plt.subplots(n, 5, figsize=(20, 4*n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i in range(n):
        zf = zf_batch[i:i+1].to(DEVICE)
        gt = target_batch[i, 0].numpy()

        mc_mean, mc_std, _ = mc_dropout_inference(model, zf, T=T)
        pred = np.clip(mc_mean[0, 0], 0, 1)
        unc = mc_std[0, 0]
        error = np.abs(pred - gt)

        axes[i, 0].imshow(gt, cmap='gray'); axes[i, 0].set_title('Ground Truth')
        axes[i, 1].imshow(zf_batch[i, 0], cmap='gray'); axes[i, 1].set_title('Zero-filled (4x)')
        axes[i, 2].imshow(pred, cmap='gray'); axes[i, 2].set_title(f'MC Mean (PSNR={compute_psnr(pred,gt):.1f})')
        im3 = axes[i, 3].imshow(error, cmap='hot', vmin=0, vmax=error.max()*0.8); axes[i, 3].set_title('Error Map')
        im4 = axes[i, 4].imshow(unc, cmap='hot', vmin=0, vmax=unc.max()*0.8); axes[i, 4].set_title('Uncertainty Map')

        for ax in axes[i]: ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'fig_mc_dropout_results.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/fig_mc_dropout_results.png")


# ============================================================
# 6. BONUS: ACCELERATION FACTOR MISMATCH
# ============================================================

def run_acceleration_mismatch_experiment(model, test_files, save_dir='results',
                                          T=20, max_slices=200):
    """Test model at different acceleration factors than training (4x).
    Uses ONLY test files to prevent data leakage."""
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print("ACCELERATION FACTOR MISMATCH EXPERIMENT")
    print(f"{'='*60}")

    accel_factors = [2, 4, 6, 8]
    results = {}

    for accel in accel_factors:
        print(f"\n--- Testing at {accel}x acceleration ---")
        dataset = FastMRIDataset(test_files, acceleration=accel,
                                  max_slices=max_slices, deterministic_mask=True)
        loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)

        psnrs, ssims, uncertainties, correlations = [], [], [], []

        for batch_idx, (zf, target) in enumerate(loader):
            zf = zf.to(DEVICE)
            mc_mean, mc_std, _ = mc_dropout_inference(model, zf, T=T)
            target_np = target.numpy()

            for i in range(zf.shape[0]):
                pred = np.clip(mc_mean[i, 0], 0, 1)
                gt = target_np[i, 0]
                unc = mc_std[i, 0]
                error = np.abs(pred - gt)

                psnrs.append(compute_psnr(pred, gt))
                ssims.append(compute_ssim(pred, gt))
                uncertainties.append(np.mean(unc))
                corr_p, _ = stats.pearsonr(unc.flatten(), error.flatten())
                correlations.append(corr_p)

        results[accel] = {
            'psnr': np.mean(psnrs),
            'ssim': np.mean(ssims),
            'uncertainty': np.mean(uncertainties),
            'pearson': np.mean(correlations)
        }
        print(f"  PSNR: {results[accel]['psnr']:.2f} dB | "
              f"SSIM: {results[accel]['ssim']:.4f} | "
              f"Mean Unc: {results[accel]['uncertainty']:.6f} | "
              f"Pearson: {results[accel]['pearson']:.4f}")

    # DEBUG CHECKS
    print(f"\n[DEBUG] PSNR at 4x (training): {results[4]['psnr']:.2f}")
    print(f"[DEBUG] PSNR at 8x (mismatch): {results[8]['psnr']:.2f}")
    if results[4]['uncertainty'] < results[8]['uncertainty']:
        print("[OK] Uncertainty increases at mismatched acceleration (8x > 4x)")
    else:
        print("[WARNING] Uncertainty did NOT increase at mismatch — check results")

    # Plot results
    _plot_acceleration_results(results, save_dir)
    _plot_matched_vs_mismatched(model, test_files, save_dir, T=T, max_slices=max_slices)

    return results


def _plot_acceleration_results(results, save_dir):
    """Plot PSNR/SSIM and uncertainty vs acceleration factor."""
    accels = sorted(results.keys())
    psnrs = [results[a]['psnr'] for a in accels]
    ssims = [results[a]['ssim'] for a in accels]
    uncs = [results[a]['uncertainty'] for a in accels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # PSNR + SSIM
    color1 = '#2196F3'
    color2 = '#4CAF50'
    ax1.plot(accels, psnrs, 'o-', color=color1, linewidth=2, markersize=8, label='PSNR (dB)')
    ax1.set_xlabel('Acceleration Factor', fontsize=12)
    ax1.set_ylabel('PSNR (dB)', color=color1, fontsize=12)
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.axvline(x=4, color='gray', linestyle='--', alpha=0.5, label='Training config (4x)')

    ax1b = ax1.twinx()
    ax1b.plot(accels, ssims, 's-', color=color2, linewidth=2, markersize=8, label='SSIM')
    ax1b.set_ylabel('SSIM', color=color2, fontsize=12)
    ax1b.tick_params(axis='y', labelcolor=color2)
    ax1.set_title('Reconstruction Quality vs Acceleration', fontsize=13)
    ax1.legend(loc='lower left'); ax1b.legend(loc='lower right')

    # Uncertainty
    ax2.plot(accels, uncs, 'D-', color='#F44336', linewidth=2, markersize=8)
    ax2.axvline(x=4, color='gray', linestyle='--', alpha=0.5, label='Training config (4x)')
    ax2.set_xlabel('Acceleration Factor', fontsize=12)
    ax2.set_ylabel('Mean Pixel Uncertainty (Std Dev)', fontsize=12)
    ax2.set_title('MC Dropout Uncertainty vs Acceleration', fontsize=13)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'fig_acceleration_mismatch.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/fig_acceleration_mismatch.png")


def _plot_matched_vs_mismatched(model, test_files, save_dir, T=20, max_slices=200):
    """Side-by-side comparison at matched (4x) vs mismatched (8x) acceleration."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    for row, accel in enumerate([4, 8]):
        dataset = FastMRIDataset(test_files, acceleration=accel,
                                  max_slices=max_slices, deterministic_mask=True)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        zf, target = next(iter(loader))
        zf = zf.to(DEVICE)

        mc_mean, mc_std, _ = mc_dropout_inference(model, zf, T=T)
        pred = np.clip(mc_mean[0, 0], 0, 1)
        gt = target[0, 0].numpy()
        error = np.abs(pred - gt)
        unc = mc_std[0, 0]

        label = f'{accel}x ({"Matched" if accel == 4 else "Mismatched"})'
        axes[row, 0].imshow(gt, cmap='gray'); axes[row, 0].set_title(f'Ground Truth')
        axes[row, 1].imshow(pred, cmap='gray'); axes[row, 1].set_title(f'Recon {label}\nPSNR={compute_psnr(pred,gt):.1f}')
        axes[row, 2].imshow(error, cmap='hot'); axes[row, 2].set_title(f'Error Map')
        axes[row, 3].imshow(unc, cmap='hot'); axes[row, 3].set_title(f'Uncertainty Map')

        for ax in axes[row]: ax.axis('off')

    plt.suptitle('Matched (4x) vs Mismatched (8x) Acceleration', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'fig_matched_vs_mismatched.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/fig_matched_vs_mismatched.png")


# ============================================================
# 7. DATA PIPELINE DEBUG
# ============================================================

def debug_data_pipeline(data_dir, save_dir='results'):
    """Visualise and verify the data pipeline."""
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print("DATA PIPELINE DEBUG")
    print(f"{'='*60}")

    dataset = FastMRIDataset(data_dir, acceleration=4, max_slices=10)
    zf, target = dataset[0]

    print(f"Zero-filled shape: {zf.shape}, range: [{zf.min():.3f}, {zf.max():.3f}]")
    print(f"Target shape:      {target.shape}, range: [{target.min():.3f}, {target.max():.3f}]")

    # Round-trip test: image -> kspace -> image
    img = target[0].numpy()
    kspace = image_to_kspace(img)
    recovered = np.abs(kspace_to_image(kspace))
    roundtrip_psnr = compute_psnr(recovered, img)
    print(f"K-space round-trip PSNR: {roundtrip_psnr:.1f} dB (should be >60)")

    if roundtrip_psnr < 50:
        print("[ERROR] Round-trip PSNR too low — FFT pipeline is broken!")
    else:
        print("[OK] FFT pipeline verified")

    # Visualise pipeline
    kspace_full = image_to_kspace(img)
    mask = create_cartesian_mask(img.shape, acceleration=4)
    kspace_under = undersample_kspace(kspace_full, mask)
    zf_recon = np.abs(kspace_to_image(kspace_under))

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    axes[0].imshow(img, cmap='gray'); axes[0].set_title('Original')
    axes[1].imshow(np.log1p(np.abs(kspace_full)), cmap='gray'); axes[1].set_title('Full k-space')
    axes[2].imshow(mask, cmap='gray', aspect='auto'); axes[2].set_title(f'Mask (4x)')
    axes[3].imshow(np.log1p(np.abs(kspace_under)), cmap='gray'); axes[3].set_title('Undersampled k-space')
    axes[4].imshow(zf_recon, cmap='gray'); axes[4].set_title(f'Zero-filled\nPSNR={compute_psnr(zf_recon, img):.1f}')
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'debug_pipeline.png'), dpi=150)
    plt.close()
    print(f"Saved: {save_dir}/debug_pipeline.png")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, help='Path to FastMRI h5 files')
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--max_train_slices', type=int, default=800)
    parser.add_argument('--max_test_slices', type=int, default=200)
    parser.add_argument('--mc_samples', type=int, default=20)
    parser.add_argument('--dropout_p', type=float, default=0.15)
    parser.add_argument('--skip_training', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    # ---- Phase 1: Data Pipeline Debug ----
    debug_data_pipeline(args.data_dir, args.results_dir)

    # ---- Phase 2: Model ----
    print(f"\n{'='*60}")
    print("MODEL SETUP")
    print(f"{'='*60}")

    model = UNetMCDropout(dropout_p=args.dropout_p).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    print(f"Device: {next(model.parameters()).device}")

    # DEBUG: forward pass test
    test_input = torch.randn(1, 1, 320, 320).to(DEVICE)
    test_output = model(test_input)
    print(f"Forward pass: {test_input.shape} -> {test_output.shape}")
    assert test_input.shape == test_output.shape, "Shape mismatch!"
    print("[OK] Model forward pass verified")

    # ---- Volume-level split (prevents data leakage) ----
    train_files, val_files, test_files = get_volume_split(args.data_dir)

    # ---- Phase 3: Training ----
    if not args.skip_training:
        print(f"\n{'='*60}")
        print("TRAINING")
        print(f"{'='*60}")

        train_set = FastMRIDataset(train_files, acceleration=4,
                                    max_slices=args.max_train_slices)
        val_set = FastMRIDataset(val_files, acceleration=4,
                                  deterministic_mask=True)
        test_set = FastMRIDataset(test_files, acceleration=4,
                                   deterministic_mask=True)

        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

        print(f"Train: {len(train_set)} | Val: {len(val_set)} | Test: {len(test_set)} slices")

        start_time = time.time()
        history = train_model(model, train_loader, val_loader,
                            num_epochs=args.epochs, lr=args.lr, save_dir=args.results_dir)
        train_time = time.time() - start_time
        print(f"Training time: {train_time/60:.1f} minutes")
    else:
        # Load checkpoint
        ckpt_path = os.path.join(args.results_dir, 'best_model.pth')
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
        print(f"Loaded checkpoint: {ckpt_path}")

        test_set = FastMRIDataset(test_files, acceleration=4, deterministic_mask=True)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # ---- Phase 4: MC Dropout Experiment ----
    model.load_state_dict(torch.load(os.path.join(args.results_dir, 'best_model.pth'),
                                      map_location=DEVICE, weights_only=True))

    core_results = run_mc_dropout_experiment(model, test_loader,
                                              save_dir=args.results_dir, T=args.mc_samples)

    # ---- Phase 5: Acceleration Mismatch (test files only) ----
    accel_results = run_acceleration_mismatch_experiment(
        model, test_files, save_dir=args.results_dir,
        T=args.mc_samples, max_slices=args.max_test_slices
    )

    # ---- Phase 6: Summary Table ----
    print(f"\n{'='*60}")
    print("FINAL RESULTS TABLE")
    print(f"{'='*60}")
    print(f"{'Accel':>6} | {'PSNR (dB)':>10} | {'SSIM':>8} | {'Mean Unc.':>10} | {'Pearson':>8} |")
    print("-" * 65)
    for a in sorted(accel_results.keys()):
        r = accel_results[a]
        marker = " <-- trained" if a == 4 else ""
        print(f"{a:>5}x | {r['psnr']:>10.2f} | {r['ssim']:>8.4f} | "
              f"{r['uncertainty']:>10.6f} | {r['pearson']:>8.4f} |{marker}")

    print(f"\nCore MC Dropout Results (4x, test set):")
    print(f"  Pearson correlation:  {core_results['pearson']:.4f}")
    print(f"  Spearman correlation: {core_results['spearman']:.4f}")
    print(f"\nAll figures saved to: {args.results_dir}/")
    print("Done!")


if __name__ == '__main__':
    main()
