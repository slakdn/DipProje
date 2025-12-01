import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from wavelet_sr import wavelet_sr_hybrid_gray, wavelet_sr_hybrid_color, bilinear_resize
import pywt
from skimage.transform import resize
from skimage.filters import gaussian


def to_gray(img_pil):
    return np.asarray(img_pil.convert('L'), dtype=np.float32) / 255.0


def to_rgb(img_pil):
    return np.asarray(img_pil.convert('RGB'), dtype=np.float32) / 255.0


def demo_grayscale():
    # Load a high-res test image (put any .png/.jpg next to this script)
    img_hr_pil = Image.open('ss.png')  # change name if needed
    img_hr = to_gray(img_hr_pil)

    scale = 2

    # Make synthetic LR (downsample)
    img_lr_pil = img_hr_pil.resize(
        (img_hr_pil.width // scale, img_hr_pil.height // scale),
        resample=Image.BICUBIC
    )
    img_lr = to_gray(img_lr_pil)

    # Baseline: bicubic
    img_bic_pil = img_lr_pil.resize(
        (img_hr_pil.width, img_hr_pil.height),
        resample=Image.BICUBIC
    )
    img_bic = to_gray(img_bic_pil)

    # Wavelet SR
    img_sr = wavelet_sr_hybrid_gray(img_lr,
                                    scale=scale,
                                    wavelet='db4',
                                    alpha=0.6,
                                    clip_val=0.2)

    # Resize SR (just in case of off-by-one)
    img_sr_resized_pil = Image.fromarray((img_sr * 255).astype(np.uint8))
    img_sr_resized_pil = img_sr_resized_pil.resize(
        (img_hr_pil.width, img_hr_pil.height),
        resample=Image.BILINEAR
    )
    img_sr_resized = to_gray(img_sr_resized_pil)

    # Compute PSNR
    psnr_bic = psnr(img_hr, img_bic, data_range=1.0)
    psnr_sr  = psnr(img_hr, img_sr_resized, data_range=1.0)

    print(f"PSNR Bicubic : {psnr_bic:.2f} dB")
    print(f"PSNR Wavelet : {psnr_sr:.2f} dB")

    # Show results
    plt.figure(figsize=(10, 8))
    plt.subplot(2, 2, 1)
    plt.imshow(img_hr, cmap='gray')
    plt.title('Original HR')
    plt.axis('off')

    plt.subplot(2, 2, 2)
    plt.imshow(img_lr, cmap='gray')
    plt.title('Simulated LR')
    plt.axis('off')

    plt.subplot(2, 2, 3)
    plt.imshow(img_bic, cmap='gray')
    plt.title('Bicubic x2')
    plt.axis('off')

    plt.subplot(2, 2, 4)
    plt.imshow(img_sr_resized, cmap='gray')
    plt.title('Wavelet SR (DWT+SWT) x2')
    plt.axis('off')

    plt.tight_layout()
    plt.show()


"""def demo_color():
    # Color example (optional)
    img_hr_pil = Image.open('peppers.png')  # put a color image here
    img_hr = to_rgb(img_hr_pil)

    scale = 2

    # Make LR
    img_lr_pil = img_hr_pil.resize(
        (img_hr_pil.width // scale, img_hr_pil.height // scale),
        resample=Image.BICUBIC
    )
    img_lr = to_rgb(img_lr_pil)

    # Baseline bicubic
    img_bic_pil = img_lr_pil.resize(
        (img_hr_pil.width, img_hr_pil.height),
        resample=Image.BICUBIC
    )
    img_bic = to_rgb(img_bic_pil)

    # Wavelet SR on Y
    img_sr = wavelet_sr_hybrid_color(img_lr,
                                     scale=scale,
                                     wavelet='db2',
                                     alpha=0.6,
                                     clip_val=0.3)

    # Show
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(img_hr)
    plt.title('Original HR')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(img_bic)
    plt.title('Bicubic x2')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(img_sr)
    plt.title('Wavelet SR x2')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

"""
if __name__ == "__main__":
    demo_grayscale()
    # demo_color()  # uncomment if you want to test color too
