# Proyek FairFace

Proyek ini mengimplementasikan model FairFace untuk analisis wajah, yang mampu memprediksi ras, jenis kelamin, dan usia dari gambar wajah. Proyek ini disusun untuk menangani seluruh siklus mulai dari pengunduhan dataset hingga inference model.

## Struktur Proyek

- **Scripts/**: Berisi skrip untuk manajemen data.
  - `download_dataset.py`: Skrip untuk mengunduh dataset FairFace dari HuggingFace.
  - `balance.py`: Skrip untuk menyeimbangkan distribusi dataset.
  - `config.py`: Skrip untuk konfigurasi dataset.
  - `data_loader.py`: Skrip untuk memuat dataset.
  - `model_architecture.py`: Skrip untuk mengimplementasikan arsitektur model.
  - `train.py`: Skrip untuk training model.
  - `evaluate.py`: Skrip untuk evaluasi model.
  - `inference.py`: Skrip untuk inferensi model.

- **Folder Deploy Projek/**: Berisi kode sumber untuk aplikasi web Flask yang digunakan untuk deployment.
- **Dataset/**: Direktori untuk menyimpan dataset yang diunduh dan diproses

## Memulai

### Prasyarat

Pastikan Anda telah menginstal Python. Anda perlu menginstal dependensi yang diperlukan.
Jika belum, Anda dapat membuat virtual environment:

```bash
python -m venv env
# Di Windows
.\env\Scripts\activate
# Di macOS/Linux
source env/bin/activate
```

Instal dependensi:
```bash
pip install -r requirements.txt
```

### 1. Unduh Dataset

Jalankan skrip unduhan untuk mengambil data dari web HuggingFace (http://huggingface.co/datasets/HuggingFaceM4/FairFace/viewer/1.25/train) :

```bash
python Scripts/download_dataset.py
```

### 2. Seimbangkan Dataset

Jalankan skrip balancing untuk memproses data:

```bash
python Scripts/balance.py
```

### 3. Konfigurasi Dataset

Jalankan skrip konfigurasi untuk memproses data:

```bash
python Scripts/config.py
```

### 4. Data Loader

Jalankan skrip data loader untuk memproses data:

```bash
python Scripts/data_loader.py
```

### 5. Model Architecture

Jalankan skrip model architecture untuk memproses data:

```bash
python Scripts/model_architecture.py
```

### 6. Training

Jalankan skrip training untuk memproses data:

```bash
python Scripts/train.py
```

### 7. Evaluation

Jalankan skrip evaluation untuk memproses data:

```bash
python Scripts/evaluate.py
```

### 8. Inference

Jalankan skrip inference untuk memproses data:

```bash
python Scripts/inference.py
```

© 2026 FairFace Detection Project.

