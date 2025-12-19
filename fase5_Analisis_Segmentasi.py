import cv2
import numpy as np
import os
import csv

folder_input = "4_Segmentasi"
output_csv = "Laporan_Segmentasi.csv"

def calculate_mean_magnitude(img):
    if img is None:
        return 0.0
        32
    return np.mean(img)

def run_segmentation_eval():
    if not os.path.exists(folder_input):
        print(f"[Error] Folder input '{folder_input}' tidak ditemukan. Pastikan Anda sudah menjalankan fase 5 segmentasi.")
        return

    print("=== MULAI FASE 5: ANALISIS KUANTITATIF SEGMENTASI ===")
    
    with open(output_csv, mode='w', newline='') as file_csv:
        writer = csv.writer(file_csv)
        writer.writerow(["Nama File", "Operator", "Objek", "Jenis Noise", "Nilai Rata-rata Intensitas (Mean Magnitude)"])
        
        files = sorted(os.listdir(folder_input))
        files = [f for f in files if f.startswith("Seg_")]
        
        if not files:
            print("Tidak ada file segmentasi yang ditemukan di folder 4_Segmented.")
            return

        print(f"Memeriksa {len(files)} file hasil segmentasi...")

        for nama_file in files:
            path_img = os.path.join(folder_input, nama_file)
            img_test = cv2.imread(path_img, cv2.IMREAD_GRAYSCALE)
            
            if img_test is None: continue
            
            mean_magnitude = calculate_mean_magnitude(img_test)
            
            parts = nama_file.split('_')
            
            operator = parts[1]
            
            objek = parts[3]
            
            jenis_noise_tag = parts[2]

            if jenis_noise_tag == "Ref":
                jenis_noise_str = "None (Referensi)"
            elif jenis_noise_tag == "SPLow":
                jenis_noise_str = "Salt & Pepper Low"
            elif jenis_noise_tag == "SPHigh":
                jenis_noise_str = "Salt & Pepper High"
            elif jenis_noise_tag == "GaussLow":
                jenis_noise_str = "Gaussian Low"
            elif jenis_noise_tag == "GaussHigh":
                jenis_noise_str = "Gaussian High"
            else:
                jenis_noise_str = "Unknown"

            print(f"[{operator} | {objek}] {jenis_noise_str} -> Mean Magnitude: {mean_magnitude:.2f}")
            writer.writerow([nama_file, operator, objek, jenis_noise_str, f"{mean_magnitude:.2f}"])

    print(f"\n=== SELESAI === Data tersimpan di: {output_csv}")

if __name__ == "__main__":
    run_segmentation_eval()