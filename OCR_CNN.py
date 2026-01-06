import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
import cv2

# ======================================================
# Tamara Debora Permata Sianipar (231011403003)
# Ujian Akhir Semester – Pengolahan Citra Digital
# ======================================================

# ======================================================
# 1. MEMUAT DATASET EMNIST LETTERS
# ======================================================
print("Menyiapkan dataset EMNIST Letters...")

(data_latih, data_uji), info = tfds.load(
    name="emnist/letters",
    split=["train", "test"],
    as_supervised=True,
    with_info=True
)

def konversi_dataset(dataset):
    gambar, label = [], []
    for img, lbl in tfds.as_numpy(dataset):
        img = np.rot90(img)                     # Koreksi orientasi gambar
        img = img.astype(np.float32) / 255.0    # Normalisasi
        gambar.append(img)
        label.append(lbl - 1)                   # Label 1–26 → 0–25
    return np.array(gambar), np.array(label)

X_latih, y_latih = konversi_dataset(data_latih)
X_uji, y_uji = konversi_dataset(data_uji)

# Menambahkan channel (grayscale)
X_latih = X_latih.reshape(-1, 28, 28, 1)
X_uji = X_uji.reshape(-1, 28, 28, 1)

print("Data latih :", X_latih.shape)
print("Data uji   :", X_uji.shape)

# ======================================================
# 2. ARSITEKTUR CNN
# ======================================================
def bangun_model_cnn():
    model = tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(26, activation='softmax')
    ])
    return model

model_cnn = bangun_model_cnn()

model_cnn.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model_cnn.summary()

# ======================================================
# 3. PROSES PELATIHAN MODEL
# ======================================================
print("\nProses pelatihan dimulai...")
model_cnn.fit(
    X_latih, y_latih,
    epochs=5,
    batch_size=256,
    validation_split=0.1,
    verbose=1
)

# ======================================================
# 4. FUNGSI OCR UNTUK 1 GAMBAR BERISI BANYAK HURUF
# ======================================================
def prediksi_ocr_multi(path_gambar, model, huruf_kecil=False):
    img = cv2.imread(path_gambar, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError("File gambar tidak ditemukan!")

    # ===============================
    # 1. PREPROCESSING
    # ===============================
    _, thresh = cv2.threshold(
        img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # ===============================
    # 2. CARI CONTOUR (SEGMENTASI)
    # ===============================
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Urutkan dari kiri ke kanan
    contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[0])

    hasil_teks = ""

    plt.figure(figsize=(12, 3))
    idx = 1

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        # Filter noise
        if w < 10 or h < 10:
            continue

        huruf_img = thresh[y:y+h, x:x+w]
        huruf_img = cv2.resize(huruf_img, (28, 28))
        huruf_img = huruf_img.astype(np.float32) / 255.0
        huruf_img = huruf_img.reshape(1, 28, 28, 1)

        # ===============================
        # 3. PREDIKSI CNN
        # ===============================
        pred = model.predict(huruf_img, verbose=0)
        kelas = np.argmax(pred)

        huruf = chr(kelas + 97) if huruf_kecil else chr(kelas + 65)
        hasil_teks += huruf

        # ===============================
        # 4. VISUALISASI
        # ===============================
        plt.subplot(1, len(contours), idx)
        plt.imshow(huruf_img[0, :, :, 0], cmap='gray')
        plt.title(huruf)
        plt.axis('off')
        idx += 1

    plt.suptitle("Hasil Segmentasi dan Prediksi Huruf")
    plt.show()

    print("\n=== HASIL OCR ===")
    print("Teks terbaca :", hasil_teks)

    return hasil_teks

    # ==================================================
    # VISUALISASI HASIL
    # ==================================================
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(img[0, :, :, 0], cmap='gray')
    plt.title("Gambar Masukan")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    label_huruf = [h[0] for h in hasil]
    nilai = [h[1] for h in hasil]
    plt.bar(label_huruf, nilai)
    plt.ylim(0, 100)
    plt.ylabel("Tingkat Kepercayaan (%)")
    plt.title("Prediksi Huruf Teratas")

    plt.tight_layout()
    plt.show()

    print("\n=== HASIL PREDIKSI OCR ===")
    for huruf, conf in hasil:
        print(f"Huruf: {huruf} | Kepercayaan: {conf:.2f}%")

    return hasil

# ======================================================
# 5. PENGUJIAN GAMBAR BERISI 4 HURUF (ATAU LEBIH)
# ======================================================
prediksi_ocr_multi("Untitled.png", model_cnn, huruf_kecil=False)

# ======================================================
# 6. MENYIMPAN MODEL
# ======================================================
model_cnn.save("cnn_emnist_letters_final.h5")
print("\nModel CNN berhasil disimpan.")
