import cv2
import numpy as np
import os

FOLDER_GRAYSCALE = "1_Grayscale"
FOLDER_NOISY = "2_Noisy"
FOLDER_OUTPUT = "3_Segmented"

TARGET_IMAGES = [
    {"folder": FOLDER_GRAYSCALE, "file": "gray_landscape.jpg", "tag": "Ref_Land"},
    {"folder": FOLDER_NOISY, "file": "SP_Low_Gray_landscape.jpg", "tag": "SPLow_Land"},
    {"folder": FOLDER_NOISY, "file": "Gauss_Low_Gray_landscape.jpg", "tag": "GaussLow_Land"},
    {"folder": FOLDER_NOISY, "file": "SP_High_Gray_landscape.jpg", "tag": "SPHigh_Land"},
    
    {"folder": FOLDER_GRAYSCALE, "file": "gray_portrait.jpg", "tag": "Ref_Port"},
    {"folder": FOLDER_NOISY, "file": "SP_Low_Gray_portrait.jpg", "tag": "SPLow_Port"},
    {"folder": FOLDER_NOISY, "file": "Gauss_Low_Gray_portrait.jpg", "tag": "GaussLow_Port"},
    {"folder": FOLDER_NOISY, "file": "SP_High_Gray_portrait.jpg", "tag": "SPHigh_Port"},
]

KERNELS = {
    'Gx': np.array([[-1, 0, 1], [-np.sqrt(2), 0, np.sqrt(2)], [-1, 0, 1]], dtype=np.float32),
    'Gy': np.array([[-1, -np.sqrt(2), -1], [0, 0, 0], [1, np.sqrt(2), 1]], dtype=np.float32)
}

def apply_freichen(img):
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    img_float = np.float64(img)

    Gx = KERNELS['Gx']
    Gy = KERNELS['Gy']
    
    grad_x = cv2.filter2D(img_float, cv2.CV_64F, Gx)
    grad_y = cv2.filter2D(img_float, cv2.CV_64F, Gy)
    
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    
    magnitude = np.clip(magnitude, 0, 255)
    return magnitude.astype(np.uint8)

def run_freichen():
    if not os.path.exists(FOLDER_OUTPUT):
        os.makedirs(FOLDER_OUTPUT)

    print("=== MULAI FASE 3: SEGMENTASI FREI-CHEN (8 Citra) ===")

    for target in TARGET_IMAGES:
        path_in = os.path.join(target['folder'], target['file'])
        
        img = cv2.imread(path_in, -1)
        
        if img is None:
            print(f"Gagal baca {path_in}. Skip.")
            continue
            
        print(f"Memproses citra: {target['file']}...")

        res_img = apply_freichen(img)
        
        if res_img is not None:
            nama_out = f"Seg_FreiChen_{target['tag']}_{target['file']}"
            path_out = os.path.join(FOLDER_OUTPUT, nama_out)
            
            cv2.imwrite(path_out, res_img)
            
    print("\n=== FASE 3: SEGMENTASI FREI-CHEN SELESAI ===")

if __name__ == "__main__":
    run_freichen()