import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

csv_path = 'Laporan_Segmentasi.csv'
if not os.path.exists(csv_path):
    csv_path = 'Tugas Akhir Segmentasi_Pengcit/Laporan_Segmentasi.csv'

df = pd.read_csv(csv_path)

def get_mse_value(operator, category_tag, orientation):
    
    mask = (df['Operator'] == operator) & \
           (df['Objek'] == category_tag) & \
           (df['Nama File'].str.contains(orientation, case=False))
    
    filtered_data = df[mask]
    if not filtered_data.empty:
        return float(filtered_data.iloc[0]['Nilai Rata-rata Intensitas (Mean Magnitude)'])
    return 0

operators = ['Roberts', 'Prewitt', 'Sobel', 'FreiChen']
labels_x = ["Gray vs SP", "Gray vs Gaussian", "Gray vs SP + Median", "Gray vs SP + Mean"]
tags = ['SP', 'Gauss', 'Med', 'Mean'] 
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

def generate_graph(orient_key, title_suffix, filename, caption):
    x = np.arange(len(labels_x))
    width = 0.18
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i, op in enumerate(operators):
        values = [get_mse_value(op, t, orient_key) for t in tags]
        ax.bar(x + (i - 1.5) * width, values, width, label=op, color=colors[i])
    
    ax.set_title('Frekuensi MSE Segmentasi', fontsize=14, pad=15)
    ax.set_ylabel('Nilai MSE', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x)
    ax.legend(loc='upper right')
    ax.grid(axis='y', linestyle='-', alpha=0.5)
    
    plt.figtext(0.5, 0.01, caption, wrap=True, horizontalalignment='center', fontsize=12, style='italic')
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig(filename, dpi=300)
    print(f"Berhasil menyimpan: {filename}")

generate_graph('Port', 'Portrait', 'Grafik_MSE_Portrait_Fix.png', 'Gambar 5.2.a Grafik MSE Potrait')
generate_graph('Land', 'Landscape', 'Grafik_MSE_Landscape_Fix.png', 'Gambar 5.2.b Grafik MSE Landscape')