import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, BatchNormalization, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# 1) load preprocessed dataset
# -----------------------------
data = np.load("fer_stress_data_images.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_val,   y_val   = data["X_val"],   data["y_val"]
X_test,  y_test  = data["X_test"],  data["y_test"]

# derive class weights (to balance Stress/No-Stress if imbalanced)
y_train_cls = np.argmax(y_train, axis=1)
class_weights_arr = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0,1]),
    y=y_train_cls
)
class_weight = {0: float(class_weights_arr[0]), 1: float(class_weights_arr[1])}
print("Class weights:", class_weight)

# -----------------------------
# 2) data augmentation
# -----------------------------
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.10,
    height_shift_range=0.10,
    horizontal_flip=True
)
datagen.fit(X_train)

# -----------------------------
# 3) build model (baseline CNN)
# -----------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(48,48,1)),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Flatten(),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dense(2, activation='softmax')  # 0 = NoStress, 1 = Stress
])

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

model.summary()

# -----------------------------
# 4) callbacks
# -----------------------------
ckpt = ModelCheckpoint(
    "stress_cnn.h5",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)
early = EarlyStopping(
    monitor="val_accuracy",
    patience=8,
    restore_best_weights=True
)
reduce = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=4,
    min_lr=1e-6,
    verbose=1
)

# -----------------------------
# 5) train
# -----------------------------
batch_size = 64
epochs = 40

history = model.fit(
    datagen.flow(X_train, y_train, batch_size=batch_size),
    steps_per_epoch=max(1, len(X_train)//batch_size),
    validation_data=(X_val, y_val),
    epochs=epochs,
    class_weight=class_weight,
    callbacks=[ckpt, early, reduce],
    verbose=1
)

# save training history
pd.DataFrame(history.history).to_csv("training_history.csv", index=False)

# plot curves
plt.figure()
plt.plot(history.history["accuracy"], label="train_acc")
plt.plot(history.history["val_accuracy"], label="val_acc")
plt.title("Accuracy")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
plt.savefig("accuracy_curve.png", dpi=150)

plt.figure()
plt.plot(history.history["loss"], label="train_loss")
plt.plot(history.history["val_loss"], label="val_loss")
plt.title("Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.savefig("loss_curve.png", dpi=150)

# save a label map for later use in realtime app
with open("label_map.json", "w") as f:
    json.dump({"0": "NoStress", "1": "Stress"}, f)

# -----------------------------
# 6) evaluate on test set
# -----------------------------
print("\nEvaluating best model on test set...")
best = tf.keras.models.load_model("stress_cnn.h5")
test_loss, test_acc = best.evaluate(X_test, y_test, verbose=0)
print(f"Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

y_prob = best.predict(X_test, batch_size=256, verbose=0)
y_pred = np.argmax(y_prob, axis=1)
y_true = np.argmax(y_test, axis=1)

print("\nClassification report:")
print(classification_report(y_true, y_pred, target_names=["NoStress","Stress"]))

cm = confusion_matrix(y_true, y_pred)
np.savetxt("confusion_matrix.csv", cm, fmt="%d", delimiter=",")

print("\nSaved files:")
print(" - stress_cnn.h5 (best model)")
print(" - training_history.csv")
print(" - accuracy_curve.png")
print(" - loss_curve.png")
print(" - confusion_matrix.csv")
print(" - label_map.json")
