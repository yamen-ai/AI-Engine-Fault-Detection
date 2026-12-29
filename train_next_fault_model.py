import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding

X = np.load("X_next_fault.npy")
y = np.load("y_next_fault.npy")

num_classes = len(np.unique(y))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

y_train_cat = to_categorical(y_train, num_classes)
y_test_cat = to_categorical(y_test, num_classes)

model = Sequential()

model.add(Embedding(
    input_dim=num_classes,
    output_dim=8,
    input_length=X.shape[1]
))

model.add(LSTM(64))
model.add(Dense(32, activation="relu"))
model.add(Dense(num_classes, activation="softmax"))

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()

model.fit(
    X_train,
    y_train_cat,
    epochs=25,
    batch_size=32,
    validation_data=(X_test, y_test_cat)
)

model.save("next_fault_predictor.h5")