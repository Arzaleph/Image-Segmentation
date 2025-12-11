import csv
import matplotlib.pyplot as plt

nama_file = []
mse_values = []

with open("Laporan_Segmentasi.csv", newline='', encoding='utf-8') as file:
    reader = csv.reader(file)
    next(reader)

    for row in reader:
        try:
            value = float(row[-1])
            nama_file.append(row[0])
            mse_values.append(value)
        except ValueError:
            continue 

plt.figure(figsize=(14, 8))
plt.bar(nama_file, mse_values)

plt.title("Grafik Perbandingan Nilai MSE untuk 32 Hasil Filter", fontsize=14, fontweight='bold')
plt.xlabel("Nama File", fontsize=12)
plt.ylabel("Nilai MSE", fontsize=12)

plt.xticks(rotation=90, fontsize=8)
plt.tight_layout()
plt.savefig("Grafik_Segmentasi.png", dpi=300)
plt.show()