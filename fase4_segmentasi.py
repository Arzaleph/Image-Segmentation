import cv2
import numpy as np
import os

folders = {"ORI": ".", "GRAY": "1_Grayscale", "NOISY": "2_Noisy", "FILT": "3_Filtering", "OUT": "4_Segmentasi"}
for f in folders.values(): 
    if not os.path.exists(f): os.makedirs(f)

TARGETS = [
    {"f": folders["ORI"], "n": "landscape.jpg", "t": "Ori_Color_Land"},
    {"f": folders["ORI"], "n": "portrait.jpg",  "t": "Ori_Color_Port"},
    {"f": folders["GRAY"], "n": "gray_landscape.jpg", "t": "Ori_Gray_Land"},
    {"f": folders["GRAY"], "n": "gray_portrait.jpg",  "t": "Ori_Gray_Port"},
    {"f": folders["NOISY"], "n": "Gauss_Low_Gray_gray_landscape.jpg", "t": "Noisy_Gauss_Land"},
    {"f": folders["NOISY"], "n": "SP_Low_Gray_gray_landscape.jpg", "t": "Noisy_SP_Land"},
    {"f": folders["NOISY"], "n": "Gauss_Low_Gray_gray_portrait.jpg", "t": "Noisy_Gauss_Port"},
    {"f": folders["NOISY"], "n": "SP_Low_Gray_gray_portrait.jpg", "t": "Noisy_SP_Port"},
    {"f": folders["FILT"], "n": "Mean_Gauss_Low_Gray_gray_landscape.jpg", "t": "Filt_Mean_Land"},
    {"f": folders["FILT"], "n": "Median_SP_Low_Gray_gray_landscape.jpg", "t": "Filt_Med_Land"},
    {"f": folders["FILT"], "n": "Mean_Gauss_Low_Gray_gray_portrait.jpg", "t": "Filt_Mean_Port"},
    {"f": folders["FILT"], "n": "Median_SP_Low_Gray_gray_portrait.jpg", "t": "Filt_Med_Port"},
]

def apply_segmentation(img, method):
    if len(img.shape) == 3: img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_f = np.float64(img)
    
    if method == 'Sobel':
        gx, gy = cv2.Sobel(img_f, cv2.CV_64F, 1, 0), cv2.Sobel(img_f, cv2.CV_64F, 0, 1)
    elif method == 'Prewitt':
        kx, ky = np.array([[1,1,1],[0,0,0],[-1,-1,-1]]), np.array([[-1,0,1],[-1,0,1],[-1,0,1]])
        gx, gy = cv2.filter2D(img_f, -1, kx), cv2.filter2D(img_f, -1, ky)
    elif method == 'Roberts':
        kx, ky = np.array([[1,0],[0,-1]]), np.array([[0,1],[-1,0]])
        gx, gy = cv2.filter2D(img_f, -1, kx), cv2.filter2D(img_f, -1, ky)
    elif method == 'FreiChen':
        s2 = np.sqrt(2)
        kx, ky = np.array([[-1,-s2,-1],[0,0,0],[1,s2,1]]), np.array([[-1,0,1],[-s2,0,s2],[-1,0,1]])
        gx, gy = cv2.filter2D(img_f, -1, kx), cv2.filter2D(img_f, -1, ky)
    
    mag = np.clip(np.sqrt(gx**2 + gy**2), 0, 255)
    return mag.astype(np.uint8)

def run_fase4():
    methods = ['Sobel', 'Prewitt', 'Roberts', 'FreiChen']
    print(f"=== FASE 4 START: Segmentasi Gabungan (4 Algoritma) ===")
    
    for m in methods:
        print(f"Memproses metode: {m}...")
        for t in TARGETS:
            img = cv2.imread(os.path.join(t['f'], t['n']), -1)
            if img is None: continue
            res = apply_segmentation(img, m)
            cv2.imwrite(os.path.join(folders["OUT"], f"Seg_{m}_{t['t']}.jpg"), res)
            
    print(f"=== SELESAI: Hasil di folder '{folders['OUT']}' ===")

if __name__ == "__main__":
    run_fase4()