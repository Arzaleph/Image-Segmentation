import cv2
import numpy as np
import os
import random

folder_grayscale = "1_Grayscale"
folder_output = "2_Noisy"

if not os.path.exists(folder_output):
    os.makedirs(folder_output)

def add_salt_pepper(image, prob):
    output = np.copy(image)
    
    if len(image.shape) == 2:
        h, w = image.shape
        channels = 1
    else:
        h, w, channels = image.shape
    
    num_noise = int(prob * h * w)
    
    for i in range(num_noise):
        y = random.randint(0, h-1)
        x = random.randint(0, w-1)
        
        type_noise = random.random()
        
        if channels == 1:
            output[y, x] = 255 if type_noise > 0.5 else 0
        else:
            output[y, x] = [255, 255, 255] if type_noise > 0.5 else [0, 0, 0]
            
    return output

def add_gaussian(image, mean, sigma):
    output = np.copy(image)
    gauss = np.random.normal(mean, sigma, output.shape)
    noisy = output + gauss
    noisy = np.clip(noisy, 0, 255)
    return noisy.astype(np.uint8)

def proses_noise_universal(path_file, nama_file, tag_warna):
    img = cv2.imread(path_file, -1)
    
    if img is None:
        print(f"[Skip] Gagal baca {nama_file}")
        return

    scale_percent = 500 / img.shape[1]
    dim = (500, int(img.shape[0] * scale_percent))
    img = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)

    print(f"Merusak ({tag_warna}): {nama_file}...")

    cv2.imwrite(os.path.join(folder_output, f"SP_Low_{tag_warna}_{nama_file}"), add_salt_pepper(img, 0.02))
    cv2.imwrite(os.path.join(folder_output, f"SP_High_{tag_warna}_{nama_file}"), add_salt_pepper(img, 0.10))

    cv2.imwrite(os.path.join(folder_output, f"Gauss_Low_{tag_warna}_{nama_file}"), add_gaussian(img, 0, 10))
    cv2.imwrite(os.path.join(folder_output, f"Gauss_High_{tag_warna}_{nama_file}"), add_gaussian(img, 0, 40))

print("=== MULAI FASE 2 (REVISI 16 GAMBAR) ===")

file_warna = ["landscape.jpg", "portrait.jpg"]
for f in file_warna:
    if os.path.exists(f):
        proses_noise_universal(f, f, "Color")

if os.path.exists(folder_grayscale):
    file_gray = os.listdir(folder_grayscale)
    for f in file_gray:
        if f.endswith((".jpg", ".png")):
            path = os.path.join(folder_grayscale, f)
            proses_noise_universal(path, f, "Gray")

print(f"=== SELESAI. Cek folder '{folder_output}' (Harusnya ada 16 file) ===")