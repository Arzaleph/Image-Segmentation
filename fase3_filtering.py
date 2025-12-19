import cv2
import numpy as np
import os

folder_input = "2_Noisy"
folder_output = "3_Filtering"

if not os.path.exists(folder_output):
    os.makedirs(folder_output)

def apply_filter_2d(channel, mode='mean', window_size=3):
    h, w = channel.shape
    output = np.zeros((h, w), dtype=np.uint8)
    pad = window_size // 2
    padded = np.pad(channel, pad, mode='reflect')
    
    for i in range(h):
        for j in range(w):
            window = padded[i:i+window_size, j:j+window_size]
            if mode == 'mean':
                val = np.mean(window)
            elif mode == 'median':
                val = np.median(window)
            output[i, j] = int(val)
    return output

def universal_filter_engine(image, mode):
    if len(image.shape) == 3: 
        b, g, r = cv2.split(image)
        return cv2.merge((apply_filter_2d(b, mode), apply_filter_2d(g, mode), apply_filter_2d(r, mode)))
    return apply_filter_2d(image, mode)

def run_fase3():
    files = [f for f in os.listdir(folder_input) if f.endswith(('.jpg', '.png'))]
    print(f"=== FASE 3 START: Filtering (Mean & Median) ===")

    for nama_file in files:
        path_in = os.path.join(folder_input, nama_file)
        img = cv2.imread(path_in, -1)
        if img is None: continue
        
        if "Gauss" in nama_file:
            mode = 'mean'
            prefix = "Mean_"
        elif "SP" in nama_file:
            mode = 'median'
            prefix = "Median_"
        else:
            continue

        print(f"Filtering {nama_file} dengan {mode}...")
        res = universal_filter_engine(img, mode)
        cv2.imwrite(os.path.join(folder_output, f"{prefix}{nama_file}"), res)
            
    print(f"=== FASE 3 SELESAI: Hasil di folder '{folder_output}' ===")

if __name__ == "__main__":
    run_fase3()