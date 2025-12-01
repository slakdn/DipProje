import numpy as np
import pywt
from PIL import Image
from skimage.transform import resize
from skimage.filters import gaussian


# ---------- Utility: simple bilinear resize using Pillow ----------
def pad_to_even(img):
    h, w = img.shape
    pad_h = 0 if (h % 2 == 0) else 1
    pad_w = 0 if (w % 2 == 0) else 1
    if pad_h or pad_w:
        img = np.pad(img, ((0, pad_h), (0, pad_w)), mode='edge')
    return img


def bilinear_resize(img, scale):
    """
    img: 2D numpy array (grayscale), values in [0,1]
    scale: integer upscaling factor (e.g., 2)
    """
    img = np.asarray(img, dtype=np.float32)
    img = np.clip(img, 0.0, 1.0)

    h, w = img.shape
    pil = Image.fromarray((img * 255.0).astype(np.uint8))
    pil_up = pil.resize((w * scale, h * scale), resample=Image.BILINEAR)
    img_up = np.asarray(pil_up).astype(np.float32) / 255.0
    return img_up


def _resize_to_match(arr, target_shape):
    """
    Resize a 2D array to match target_shape, preserving float range.
    """
    return resize(
        arr,
        output_shape=target_shape,
        order=1,           # bilinear
        mode="reflect",
        anti_aliasing=False,
        preserve_range=True,
    ).astype(np.float32)


# ---------- Core: Hybrid DWT + SWT SR (grayscale) ----------

def wavelet_sr_hybrid_gray(img_lr,
                           scale=2,
                           wavelet='db2',
                           alpha=0.6,
                           clip_val=0.3):
    """
    Hybrid DWT + SWT wavelet-based super-resolution (grayscale).

    img_lr : 2D numpy array in [0,1]
    """
    if scale != 2:
        raise ValueError("This implementation currently supports only scale = 2")

    # Ensure float32 in [0,1]
    img_lr = np.asarray(img_lr, dtype=np.float32)
    img_lr = np.clip(img_lr, 0.0, 1.0)

    # ---- Step 1: Upsample LR image (bilinear) ----
    img_up = bilinear_resize(img_lr, scale=scale)  # ~ (2H, 2W)

    # ---- Step 2: 1-level DWT on upsampled image (base HF) ----
    cA_d, (cH_d, cV_d, cD_d) = pywt.dwt2(img_up, wavelet)

    # ---- Step 3: SWT on padded LR image (stable HF estimate) ----
    img_lr_even = pad_to_even(img_lr)
    coeffs_swt = pywt.swt2(img_lr_even, wavelet, level=1)
    cA_s, (cH_s, cV_s, cD_s) = coeffs_swt[0]

    # ---- Step 3.5: match SWT HF sizes to DWT HF sizes ----
    target_shape = cH_d.shape
    if cH_s.shape != target_shape:
        cH_s = _resize_to_match(cH_s, target_shape)
    if cV_s.shape != target_shape:
        cV_s = _resize_to_match(cV_s, target_shape)
    if cD_s.shape != target_shape:
        cD_s = _resize_to_match(cD_s, target_shape)

    # ---- Step 4: smarter HF fusion + boost ----
    # gamma: how much we trust SWT vs DWT (0..1)
    gamma = 0.8
    # gain: overall sharpening gain on HF bands
    gain = 1.3

    cH = gain * ((1.0 - gamma) * cH_d + gamma * cH_s)
    cV = gain * ((1.0 - gamma) * cV_d + gamma * cV_s)
    cD = gain * ((1.0 - gamma) * cD_d + gamma * cD_s)

    # Optional mild clipping (smaller than before)
    cH = np.clip(cH, -clip_val, clip_val)
    cV = np.clip(cV, -clip_val, clip_val)
    cD = np.clip(cD, -clip_val, clip_val)

    # ---- Step 5: reconstruct SR via inverse DWT ----
    img_sr = pywt.idwt2((cA_d, (cH, cV, cD)), wavelet)

    # ---- Step 6: extra unsharp masking in image domain ----
    # (This makes edges visibly sharper than bicubic.)
    base = gaussian(img_sr, sigma=0.8, preserve_range=True)
    detail = img_sr - base
    k = 0.7  # strength of unsharp mask
    img_sr = img_sr + k * detail

    # Final clamp
    img_sr = np.clip(img_sr, 0.0, 1.0).astype(np.float32)
    return img_sr


# ---------- Color support (SR on Y channel only) ----------

def rgb_to_ycbcr(img_rgb):
    """
    img_rgb: HxWx3 array, values in [0,1]
    Returns: Y, Cb, Cr each HxW
    """
    img_rgb = np.clip(np.asarray(img_rgb, dtype=np.float32), 0.0, 1.0)
    R = img_rgb[..., 0]
    G = img_rgb[..., 1]
    B = img_rgb[..., 2]

    # ITU-R BT.601 conversion
    Y  = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = -0.168736 * R - 0.331264 * G + 0.5 * B + 0.5
    Cr = 0.5 * R - 0.418688 * G - 0.081312 * B + 0.5

    return Y, Cb, Cr


def ycbcr_to_rgb(Y, Cb, Cr):
    """
    Inputs: Y, Cb, Cr each HxW
    Output: HxWx3 RGB image in [0,1]
    """
    Y = np.asarray(Y, dtype=np.float32)
    Cb = np.asarray(Cb, dtype=np.float32)
    Cr = np.asarray(Cr, dtype=np.float32)

    Cb_shift = Cb - 0.5
    Cr_shift = Cr - 0.5

    R = Y + 1.402 * Cr_shift
    G = Y - 0.344136 * Cb_shift - 0.714136 * Cr_shift
    B = Y + 1.772 * Cb_shift

    img_rgb = np.stack([R, G, B], axis=-1)
    img_rgb = np.clip(img_rgb, 0.0, 1.0)
    return img_rgb.astype(np.float32)


def wavelet_sr_hybrid_color(img_lr_rgb,
                            scale=2,
                            wavelet='db2',
                            alpha=0.6,
                            clip_val=0.3):
    """
    Apply hybrid wavelet SR only on luminance (Y), bilinear on Cb/Cr.

    img_lr_rgb: HxWx3 array, values in [0,1]
    Returns: H*scale x W*scale x 3 SR RGB image.
    """
    img_lr_rgb = np.clip(np.asarray(img_lr_rgb, dtype=np.float32), 0.0, 1.0)

    # Convert to YCbCr
    Y, Cb, Cr = rgb_to_ycbcr(img_lr_rgb)

    # SR on Y channel
    Y_sr = wavelet_sr_hybrid_gray(Y, scale=scale, wavelet=wavelet,
                                  alpha=alpha, clip_val=clip_val)

    # Upscale Cb, Cr
    Cb_sr = bilinear_resize(Cb, scale=scale)
    Cr_sr = bilinear_resize(Cr, scale=scale)

    # Back to RGB
    img_sr_rgb = ycbcr_to_rgb(Y_sr, Cb_sr, Cr_sr)
    return img_sr_rgb
