import cv2
import numpy as np
import os

image = "D:\Coding\Gamaforce\gmforc.png"

def detect_by_color(image):
    """Deteksi objek berdasarkan warna spesifik"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = image.shape[:2]
    
    detections = []
    
    # Range warna untuk Landzone (hijau)
    lower_green = np.array([40, 50, 50])
    upper_green = np.array([80, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    # Range warna untuk Dropzone (biru)
    lower_blue = np.array([100, 50, 50])
    upper_blue = np.array([130, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Range warna untuk Bucket (merah)
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = mask_red1 + mask_red2
    
    # Deteksi Landzone (hijau)
    contours_green, _ = cv2.findContours(mask_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours_green:
        largest_green = max(contours_green, key=cv2.contourArea)
        if cv2.contourArea(largest_green) > 1000:
            x, y, w, h = cv2.boundingRect(largest_green)
            detections.append(("LANDZONE", (x, y, w, h), (0, 255, 0)))
    
    # Deteksi Dropzone (biru)
    contours_blue, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours_blue:
        largest_blue = max(contours_blue, key=cv2.contourArea)
        if cv2.contourArea(largest_blue) > 1000:
            x, y, w, h = cv2.boundingRect(largest_blue)
            detections.append(("DROPZONE", (x, y, w, h), (255, 0, 0)))
    
    # Deteksi Bucket (merah)
    contours_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours_red:
        largest_red = max(contours_red, key=cv2.contourArea)
        if cv2.contourArea(largest_red) > 500:
            x, y, w, h = cv2.boundingRect(largest_red)
            detections.append(("BUCKET", (x, y, w, h), (0, 0, 255)))
    
    # Jika ada yang tidak terdeteksi, gunakan fallback
    if len(detections) < 3:
        print("Beberapa objek tidak terdeteksi, menggunakan fallback...")
        # Fallback: deteksi berdasarkan area terang/gelap
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        large_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000:
                large_contours.append(contour)
        
        if len(large_contours) >= 3:
            large_contours = sorted(large_contours, key=cv2.contourArea, reverse=True)[:3]
            
            # Cek objek mana yang sudah terdeteksi
            detected_labels = [det[0] for det in detections]
            
            if "LANDZONE" not in detected_labels and len(large_contours) > 0:
                x, y, w, h = cv2.boundingRect(large_contours[0])
                detections.append(("LANDZONE", (x, y, w, h), (0, 255, 0)))
            
            if "DROPZONE" not in detected_labels and len(large_contours) > 1:
                x, y, w, h = cv2.boundingRect(large_contours[1])
                detections.append(("DROPZONE", (x, y, w, h), (255, 0, 0)))
            
            if "BUCKET" not in detected_labels and len(large_contours) > 2:
                x, y, w, h = cv2.boundingRect(large_contours[2])
                detections.append(("BUCKET", (x, y, w, h), (0, 0, 255)))
    
    return detections

def draw_detections(image, detections):
    """Gambar bounding box dan tanda + pada gambar"""
    result = image.copy()
    
    for label, (x, y, w, h), color in detections:
        # Gambar bounding box tebal
        cv2.rectangle(result, (x, y), (x + w, y + h), color, 3)
        
        # Gambar tanda + di tengah
        center_x = x + w // 2
        center_y = y + h // 2
        cross_size = min(w, h) // 4
        
        # Garis horizontal
        cv2.line(result, 
                (center_x - cross_size, center_y),
                (center_x + cross_size, center_y), 
                color, 3)
        # Garis vertikal
        cv2.line(result,
                (center_x, center_y - cross_size),
                (center_x, center_y + cross_size),
                color, 3)
        
        # Gambar label dengan background
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2
        
        text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
        cv2.rectangle(result, 
                     (x, y - text_size[1] - 10),
                     (x + text_size[0], y),
                     color, -1)
        
        cv2.putText(result, label, (x, y - 5),
                   font, font_scale, (255, 255, 255), thickness)
    
    return result

def show_color_masks(image):
    """Tampilkan mask warna untuk debugging"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Mask hijau (Landzone)
    lower_green = np.array([40, 50, 50])
    upper_green = np.array([80, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    # Mask biru (Dropzone)
    lower_blue = np.array([100, 50, 50])
    upper_blue = np.array([130, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Mask merah (Bucket)
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)
    
    # Tampilkan masks
    cv2.imshow('Mask Hijau (Landzone)', mask_green)
    cv2.imshow('Mask Biru (Dropzone)', mask_blue)
    cv2.imshow('Mask Merah (Bucket)', mask_red)

def main():
    print("🎯 PROGRAM DETEKSI OBJEK BERDASARKAN WARNA")
    print("=" * 50)
    
    # Cari file gambar
    image_files = []
    for file in os.listdir("."):
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            image_files.append(file)
    
    if not image_files:
        print("❌ Tidak ada file gambar ditemukan!")
        return
    
    print("📁 File gambar ditemukan:")
    for i, file in enumerate(image_files):
        print(f"  {i+1}. {file}")
    
    # Gunakan gambar pertama
    image_path = image_files[0]
    print(f"\n✅ Menggunakan gambar: {image_path}")
    
    # Baca gambar
    image = cv2.imread(image_path)
    if image is None:
        print("❌ Gagal membaca gambar!")
        return
    
    print(f"📐 Ukuran gambar: {image.shape[1]} x {image.shape[0]}")
    
    # Deteksi objek berdasarkan warna
    print("\n🔍 Menganalisis warna...")
    detections = detect_by_color(image)
    
    # Gambar hasil deteksi
    result = draw_detections(image, detections)
    
    # Tampilkan hasil
    cv2.imshow('Gambar Asli', image)
    cv2.imshow('HASIL DETEKSI - Tekan ESC untuk keluar', result)
    
    # Tampilkan mask warna untuk debugging
    show_color_masks(image)
    
    # Simpan hasil
    cv2.imwrite('HASIL_DETEKSI_WARNA.jpg', result)
    
    # Tampilkan informasi
    print("\n✅ HASIL DETEKSI:")
    print("=" * 30)
    for label, (x, y, w, h), color in detections:
        center_x = x + w // 2
        center_y = y + h // 2
        print(f"🎯 {label}")
        print(f"   📍 Posisi: ({x}, {y})")
        print(f"   📏 Ukuran: {w} x {h} pixels")
        print(f"   🎯 Center: ({center_x}, {center_y})")
        print(f"   📊 Area: {w * h} pixels")
        print()
    
    print(f"💾 Hasil disimpan: HASIL_DETEKSI_WARNA.jpg")
    print("\n🎯 Tips:")
    print("   - Lihat window 'Mask' untuk melihat area yang dideteksi")
    print("   - Tekan ESC pada window manapun untuk keluar")
    
    # Tunggu ESC key
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
    
    cv2.destroyAllWindows()
    print("\n👋 Program selesai!")

if __name__ == "__main__":
    main()