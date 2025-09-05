import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

def load_data(base_path):
    X, y = [], []
    stress_emotions = ["angry", "fear", "sad"]
    
    for emotion in os.listdir(base_path):
        emotion_path = os.path.join(base_path, emotion)
        if not os.path.isdir(emotion_path):
            continue
        label = 1 if emotion in stress_emotions else 0
        for img_file in os.listdir(emotion_path):
            img_path = os.path.join(emotion_path, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (48,48))
            X.append(img)
            y.append(label)
    X = np.array(X, dtype='float32') / 255.0
    X = np.expand_dims(X, -1)  # (N,48,48,1)
    y = to_categorical(np.array(y), num_classes=2)
    return X, y

# Load train and test data
X_train, y_train = load_data("archive/train")
X_temp, y_temp = load_data("archive/test")

# Split test folder into validation and test
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=np.argmax(y_temp,axis=1))

# Save preprocessed arrays
np.savez_compressed("fer_stress_data_images.npz",
                    X_train=X_train, y_train=y_train,
                    X_val=X_val, y_val=y_val,
                    X_test=X_test, y_test=y_test)

print("Preprocessing done!")
print("Train:", X_train.shape, y_train.shape)
print("Val:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)
