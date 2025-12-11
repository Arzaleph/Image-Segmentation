import cv2
import os

folder_input = "."  
folder_output = "1_Grayscale" 

if not os.path.exists(folder_output):
    os.makedirs(folder_output)
    print(f"[Info] Membuat folder baru: {folder_output}")

def proses_grayscale(nama_file):
    path_asli = os.path.join(folder_input, nama_file)

    img = cv2.imread(path_asli)
    
    if img is None:
        print(f"[Error] Gagal membaca {nama_file}. Cek nama file/lokasi!")
        return

    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    nama_baru = "gray_" + nama_file
    path_simpan = os.path.join(folder_output, nama_baru)
    cv2.imwrite(path_simpan, img_gray)
    
    print(f"[Sukses] {nama_file} -> {path_simpan}")

print("=== MULAI FASE 1: KONVERSI GRAYSCALE ===")

proses_grayscale("landscape.jpg")
proses_grayscale("portrait.jpg") 

print("=== SELESAI ===")