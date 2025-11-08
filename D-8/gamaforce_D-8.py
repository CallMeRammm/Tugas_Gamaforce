import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def load_image_from_file(file_path):
    """Memuat gambar dari file lokal"""
    if not os.path.exists(file_path):
        print(f"File {file_path} tidak ditemukan!")
        return None
    
    image = cv2.imread(file_path)
    if image is None:
        print("Gagal memuat gambar!")
        return None
    
    print(f"Gambar berhasil dimuat: {image.shape}")
    return image

def apply_canny_filter(image, low_threshold=50, high_threshold=150):
    """Menerapkan filter Canny untuk deteksi tepi"""
    # Konversi ke grayscale jika perlu
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    edges = cv2.Canny(gray, low_threshold, high_threshold)
    return edges

def apply_sobel_filter(image):
    """Menerapkan filter Sobel untuk deteksi tepi"""
    # Konversi ke grayscale jika perlu
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Sobel dalam arah X
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    # Sobel dalam arah Y
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    # Magnitudo gradien
    sobel_combined = cv2.magnitude(sobel_x, sobel_y)
    # Konversi ke 8-bit
    sobel_combined = np.uint8(sobel_combined)
    return sobel_combined

def apply_bilateral_filter(image, d=9, sigma_color=75, sigma_space=75):
    """Menerapkan filter bilateral untuk noise reduction"""
    if len(image.shape) == 2:
        # Jika gambar grayscale, konversi ke BGR dulu
        image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        filtered = cv2.bilateralFilter(image_bgr, d, sigma_color, sigma_space)
        return filtered
    else:
        filtered = cv2.bilateralFilter(image, d, sigma_color, sigma_space)
        return filtered

def display_results(original, canny, sobel, bilateral, filename="hasil_filter.png"):
    """Menampilkan hasil semua filter"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Gambar asli
    if len(original.shape) == 3:
        axes[0,0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    else:
        axes[0,0].imshow(original, cmap='gray')
    axes[0,0].set_title('Gambar Asli')
    axes[0,0].axis('off')
    
    # Filter Canny
    axes[0,1].imshow(canny, cmap='gray')
    axes[0,1].set_title('Filter Canny (Edge Detection)')
    axes[0,1].axis('off')
    
    # Filter Sobel
    axes[1,0].imshow(sobel, cmap='gray')
    axes[1,0].set_title('Filter Sobel (Gradient)')
    axes[1,0].axis('off')
    
    # Filter Bilateral
    if len(bilateral.shape) == 3:
        axes[1,1].imshow(cv2.cvtColor(bilateral, cv2.COLOR_BGR2RGB))
    else:
        axes[1,1].imshow(bilateral, cmap='gray')
    axes[1,1].set_title('Filter Bilateral (Noise Reduction)')
    axes[1,1].axis('off')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

def main():
    print("Program Penerapan Filter Canny, Sobel, dan Bilateral")
    print("=" * 50)
    
    # Ganti dengan path file gambar Anda
    file_path = "D:/Coding/Gamaforce/D-8/tulip.jpg"

    # Load gambar
    original_image = load_image_from_file(file_path)
    if original_image is None:
        return
    
    print("\nMenerapkan filter...")
    
    # Terapkan semua filter
    canny_result = apply_canny_filter(original_image)
    sobel_result = apply_sobel_filter(original_image)
    bilateral_result = apply_bilateral_filter(original_image)
    
    print("Filter berhasil diterapkan!")
    
    # Tampilkan hasil
    display_results(original_image, canny_result, sobel_result, bilateral_result)
    
    # Simpan hasil individual
    cv2.imwrite('canny_result.jpg', canny_result)
    cv2.imwrite('sobel_result.jpg', sobel_result)
    cv2.imwrite('bilateral_result.jpg', bilateral_result)
    
    print("\nHasil tersimpan:")
    print("- hasil_filter.png (gabungan semua hasil)")
    print("- canny_result.jpg")
    print("- sobel_result.jpg") 
    print("- bilateral_result.jpg")

def demo_multiple_parameters():
    """Demo dengan berbagai parameter untuk menunjukkan perbedaan"""
    print("\n" + "="*50)
    print("DEMO PARAMETER BERBEDA")
    print("="*50)
    
    # Load gambar untuk demo
    file_path = "D:/Coding/Gamaforce/D-8/tulip.jpg"
    
    original_image = load_image_from_file(file_path)
    if original_image is None:
        return
    
    # Canny dengan parameter berbeda
    canny_low = cv2.Canny(cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY), 30, 100)
    canny_high = cv2.Canny(cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY), 100, 200)
    
    # Bilateral dengan parameter berbeda
    bilateral_soft = cv2.bilateralFilter(original_image, 5, 50, 50)
    bilateral_strong = cv2.bilateralFilter(original_image, 15, 100, 100)
    
    # Tampilkan perbandingan parameter
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Baris 1: Canny comparisons
    axes[0,0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    axes[0,0].set_title('Gambar Asli')
    axes[0,0].axis('off')
    
    axes[0,1].imshow(canny_low, cmap='gray')
    axes[0,1].set_title('Canny: Low Threshold\n(30, 100) - Lebih banyak tepi')
    axes[0,1].axis('off')
    
    axes[0,2].imshow(canny_high, cmap='gray')
    axes[0,2].set_title('Canny: High Threshold\n(100, 200) - Tepi lebih kuat')
    axes[0,2].axis('off')
    
    # Baris 2: Bilateral comparisons
    axes[1,0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    axes[1,0].set_title('Gambar Asli')
    axes[1,0].axis('off')
    
    axes[1,1].imshow(cv2.cvtColor(bilateral_soft, cv2.COLOR_BGR2RGB))
    axes[1,1].set_title('Bilateral: Soft\n(d=5, σ=50) - Smoothing ringan')
    axes[1,1].axis('off')
    
    axes[1,2].imshow(cv2.cvtColor(bilateral_strong, cv2.COLOR_BGR2RGB))
    axes[1,2].set_title('Bilateral: Strong\n(d=15, σ=100) - Smoothing kuat')
    axes[1,2].axis('off')
    
    plt.tight_layout()
    plt.savefig('perbandingan_parameter.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # Jalankan program utama
    main()
    
    # Tanya apakah ingin melihat demo parameter
    demo_choice = input("\nIngin melihat demo dengan parameter berbeda? (y/n): ").lower()
    if demo_choice == 'y':
        demo_multiple_parameters()
    
    print("\nProgram selesai!")