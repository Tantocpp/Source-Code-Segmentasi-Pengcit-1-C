import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import filters, restoration
from skimage.metrics import mean_squared_error
import os

# -------------------------------
# 1. FUNGSI TAMBAHAN
# -------------------------------

def add_salt_pepper_noise(img, prob=0.02):
    output = np.copy(img)
    thres = 1 - prob
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            rdn = np.random.rand()
            if rdn < prob:
                output[i][j] = 0
            elif rdn > thres:
                output[i][j] = 255
    return output

def add_gaussian_noise(img, mean=0, var=0.01):
    sigma = var ** 0.5
    gauss = np.random.normal(mean, sigma, img.shape)
    noisy = img + gauss * 255
    return np.clip(noisy, 0, 255).astype(np.uint8)

def median_filter(img):
    return cv2.medianBlur(img, 3)

def gaussian_filter(img):
    return cv2.GaussianBlur(img, (5,5), 0)

def roberts_edge(img):
    # Manual kernel Roberts
    kernel_x = np.array([[1, 0], [0, -1]])
    kernel_y = np.array([[0, 1], [-1, 0]])
    gx = cv2.filter2D(img, -1, kernel_x)
    gy = cv2.filter2D(img, -1, kernel_y)
    return np.sqrt(gx**2 + gy**2).astype(np.uint8)

def prewitt_edge(img):
    kernel_x = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])
    kernel_y = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]])
    gx = cv2.filter2D(img, -1, kernel_x)
    gy = cv2.filter2D(img, -1, kernel_y)
    return np.sqrt(gx**2 + gy**2).astype(np.uint8)

def sobel_edge(img):
    return cv2.Canny(img, 50, 150)  # Canny digunakan terpisah; Sobel:
    # gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    # gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    # return np.sqrt(gx**2 + gy**2).astype(np.uint8)

def sobel_edge_manual(img):
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    return np.sqrt(gx**2 + gy**2).astype(np.uint8)

def frei_chen_edge(img):
    # Approximate Frei-Chen using Prewitt-like kernels but rotated
    k1 = np.array([[1, np.sqrt(2), 1], [0, 0, 0], [-1, -np.sqrt(2), -1]])
    k2 = np.array([[1, 0, -1], [np.sqrt(2), 0, -np.sqrt(2)], [1, 0, -1]])
    k3 = np.array([[0, -1, -np.sqrt(2)], [1, 0, -1], [np.sqrt(2), 1, 0]])
    k4 = np.array([[-np.sqrt(2), -1, 0], [-1, 0, 1], [0, 1, np.sqrt(2)]])
    g1 = cv2.filter2D(img.astype(np.float32), -1, k1)
    g2 = cv2.filter2D(img.astype(np.float32), -1, k2)
    g3 = cv2.filter2D(img.astype(np.float32), -1, k3)
    g4 = cv2.filter2D(img.astype(np.float32), -1, k4)
    edge = np.sqrt(g1**2 + g2**2 + g3**2 + g4**2)
    return np.clip(edge, 0, 255).astype(np.uint8)

def canny_edge(img):
    return cv2.Canny(img, 50, 150)

def compute_mse(original, processed):
    # Resize processed to match original if needed
    if original.shape != processed.shape:
        processed = cv2.resize(processed, (original.shape[1], original.shape[0]))
    return mean_squared_error(original, processed)

# -------------------------------
# 2. MAIN SCRIPT
# -------------------------------

if __name__ == "__main__":
    images = {
        'portrait': cv2.imread('portrait.jpg', cv2.IMREAD_GRAYSCALE),
        'landscape': cv2.imread('landscape.jpg', cv2.IMREAD_GRAYSCALE)
    }

    if images['portrait'] is None or images['landscape'] is None:
        print("⚠️ Pastikan file 'portrait.jpg' dan 'landscape.jpg' ada di folder ini!")
        exit()

    noise_types = ['salt_pepper', 'gaussian']
    methods = {
        'Robert': roberts_edge,
        'Prewitt': prewitt_edge,
        'Sobel': sobel_edge_manual,
        'Frei-Chen': frei_chen_edge,
        'Canny': canny_edge
    }

    results = {
        'portrait': {nt: {} for nt in noise_types},
        'landscape': {nt: {} for nt in noise_types}
    }

    # Buat folder output
    os.makedirs('output', exist_ok=True)

    for img_name, img in images.items():
        print(f"\nMemproses {img_name}...")
        original = img.copy()

        for noise_type in noise_types:
            if noise_type == 'salt_pepper':
                noisy = add_salt_pepper_noise(img, prob=0.02)
                restored = median_filter(noisy)
            else:  # gaussian
                noisy = add_gaussian_noise(img, var=0.005)
                restored = gaussian_filter(noisy)

            # Simpan citra noise dan restorasi
            cv2.imwrite(f'output/{img_name}_{noise_type}_noisy.jpg', noisy)
            cv2.imwrite(f'output/{img_name}_{noise_type}_restored.jpg', restored)

            for name, func in methods.items():
                edge = func(restored)
                mse_val = compute_mse(original, edge)
                results[img_name][noise_type][name] = mse_val

                # Simpan hasil edge
                cv2.imwrite(f'output/{img_name}_{noise_type}_{name}.jpg', edge)

    # -------------------------------
    # 3. TAMPILKAN & SIMPAN TABEL DAN GRAFIK
    # -------------------------------

    def plot_mse_bar_chart(img_name, noise_type, data):
        names = list(data.keys())
        mse_vals = list(data.values())
        best_idx = np.argmin(mse_vals)  # MSE terkecil = terbaik

        colors = ['skyblue'] * len(mse_vals)
        colors[best_idx] = 'orange'

        plt.figure(figsize=(8, 5))
        bars = plt.bar(names, mse_vals, color=colors)
        plt.title(f'MSE Comparison ({img_name.title()} - {noise_type.replace("_", " ").title()})')
        plt.ylabel('MSE')
        plt.xticks(rotation=45)
        for bar, val in zip(bars, mse_vals):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(mse_vals)*0.01,
                     f'{val:.2f}', ha='center', va='bottom')
        plt.tight_layout()
        plt.savefig(f'output/{img_name}_{noise_type}_mse_bar.png')
        plt.close()

    # Cetak tabel teks & buat grafik
    print("\n" + "="*80)
    print("TABEL MSE: PORTRAIT")
    print("="*80)
    print(f"{'Metode':<12} | {'Salt & Pepper':<15} | {'Gaussian':<15}")
    print("-"*80)
    portrait_sp = results['portrait']['salt_pepper']
    portrait_gauss = results['portrait']['gaussian']
    for method in methods:
        sp_val = portrait_sp[method]
        gauss_val = portrait_gauss[method]
        print(f"{method:<12} | {sp_val:<15.2f} | {gauss_val:<15.2f}")
    plot_mse_bar_chart('portrait', 'salt_pepper', portrait_sp)
    plot_mse_bar_chart('portrait', 'gaussian', portrait_gauss)

    print("\n" + "="*80)
    print("TABEL MSE: LANDSCAPE")
    print("="*80)
    print(f"{'Metode':<12} | {'Salt & Pepper':<15} | {'Gaussian':<15}")
    print("-"*80)
    landscape_sp = results['landscape']['salt_pepper']
    landscape_gauss = results['landscape']['gaussian']
    for method in methods:
        sp_val = landscape_sp[method]
        gauss_val = landscape_gauss[method]
        print(f"{method:<12} | {sp_val:<15.2f} | {gauss_val:<15.2f}")
    plot_mse_bar_chart('landscape', 'salt_pepper', landscape_sp)
    plot_mse_bar_chart('landscape', 'gaussian', landscape_gauss)

    print("\n✅ Semua output tersimpan di folder 'output/'")
    print("📁 File yang dihasilkan:")
    print("   - Citra asli dengan noise")
    print("   - Citra hasil restorasi")
    print("   - Hasil segmentasi (edge detection) untuk tiap metode")
    print("   - Grafik bar chart MSE per kondisi")
