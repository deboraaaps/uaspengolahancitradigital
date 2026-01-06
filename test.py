import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
from keras import layers, models

# ==============================
# SETTING (KAMU YANG PILIH)
# ==============================
EPOCHS = 5
BATCH_SIZE = 128

# ==============================
# LOAD DATASET
# ==============================
print("Memuat EMNIST Letters...")

(ds_train, ds_test), _ = tfds.load(
    'emnist/letters',
    split=['train', 'test'],
    as_supervised=True,
    with_info=True
)

def prepare(ds):
    X, y = [], []
    for img, label in tfds.as_numpy(ds):
        img = np.rot90(img)
        img = img.astype('float32') / 255.0
        X.append(img)
        y.append(label - 1)
    return np.array(X)[..., None], np.array(y)

X_train, y_train = prepare(ds_train)
X_test, y_test = prepare(ds_test)

print("Train:", X_train.shape, "Test:", X_test.shape)

# ==============================
# MODEL CNN
# ==============================
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(26, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ==============================
# TRAINING
# ==============================
print("\nMulai training...")
history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    verbose=1
)

# ==============================
# EVALUASI AKURASI (INI YANG KAMU TANYA)
# ==============================
loss, acc = model.evaluate(X_test, y_test, verbose=0)

print("\n==============================")
print(f"Akurasi TEST CNN : {acc*100:.2f}%")
print("==============================")

# ==============================
# SIMPAN MODEL
# ==============================
model.save("model_ocr_emnist.h5")
print("Model disimpan.")
