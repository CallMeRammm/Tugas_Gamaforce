import cv2
import numpy as np

def detect_red_apple(image_path):
    # Baca gambar
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Tidak dapat membaca gambar {image_path}")
        return None
    
    # Konversi ke HSV untuk deteksi warna yang lebih baik
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Range warna MERAH dalam HSV
    # Merah rendah (0-10 derajat)
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    
    # Merah tinggi (170-180 derajat)  
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    
    # Buat mask untuk kedua range merah
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    
    # Gabungkan kedua mask
    red_mask = cv2.bitwise_or(mask1, mask2)
    
    return red_mask, img

# Program utama
def main():
    # Ganti dengan path gambar Anda
    image_path = "D:\Coding\Gamaforce\D-1\gmforce.png"
    
    # Deteksi warna merah
    red_mask, original_img = detect_red_apple(image_path)
    
    if red_mask is not None:
        # Simpan hasil
        cv2.imwrite("red_detection_mask.png", red_mask)
        print("Mask deteksi merah disimpan sebagai: red_detection_mask.png")
        
        # Atur ukuran window
        window_width = 800
        window_height = 600
        
        # Buat window dengan ukuran khusus
        cv2.namedWindow('Gambar Asli', cv2.WINDOW_NORMAL)
        cv2.namedWindow('Deteksi Warna Merah', cv2.WINDOW_NORMAL)
        
        # Set ukuran window
        cv2.resizeWindow('Gambar Asli', window_width, window_height)
        cv2.resizeWindow('Deteksi Warna Merah', window_width, window_height)
        
        # Tampilkan hasil
        cv2.imshow('Gambar Asli', original_img)
        cv2.imshow('Deteksi Warna Merah', red_mask)
        
        # Hitung persentase area merah
        total_pixels = red_mask.shape[0] * red_mask.shape[1]
        red_pixels = np.sum(red_mask == 255)
        red_percentage = (red_pixels / total_pixels) * 100
        
        print(f"Area merah terdeteksi: {red_percentage:.2f}% dari gambar")
        print(f"Ukuran window: {window_width} x {window_height}")
        
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()