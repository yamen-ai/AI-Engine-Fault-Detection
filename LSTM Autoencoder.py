import pandas as pd
import numpy as np
df = pd.read_csv("engine_smart_fault_data.csv")
df.head()


#time series data needs to be converted into sequences for LSTM autoencoder
def create_sequences(data, window_size):
    sequences = []
    for i in range(len(data) - window_size):
        seq = data[i:i+window_size]
        sequences.append(seq)
    return np.array(sequences)

features = df[["rpm","engine_temperature","engine_load"]]

#scale the features for better performance of the autoencoder
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

scaled = scaler.fit_transform(features)

window_size = 20
X_seq = create_sequences(scaled, window_size)

#focus on training the autoencoder only on normal data
labels = df["anomaly"].values[window_size:]

X_normal_seq = X_seq[labels == 0]

#build the LSTM autoencoder model
from tensorflow.keras.layers import LSTM, RepeatVector, TimeDistributed, Dense
from tensorflow.keras.models import Sequential

timesteps = X_normal_seq.shape[1]
n_features = X_normal_seq.shape[2]

model = Sequential()

model.add(LSTM(64, activation="relu", input_shape=(timesteps, n_features), return_sequences=False))
model.add(RepeatVector(timesteps))
model.add(LSTM(64, activation="relu", return_sequences=True))
model.add(TimeDistributed(Dense(n_features)))

model.compile(optimizer="adam", loss="mse")

model.summary()

#train the autoencoder
history = model.fit(
    X_normal_seq,
    X_normal_seq,
    epochs=40,
    batch_size=32,
    validation_split=0.1,
    shuffle=True
)

#calculate reconstruction error on the entire dataset
X_pred = model.predict(X_seq)

mse = np.mean(np.power(X_seq - X_pred, 2), axis=(1,2))

df_seq = df.iloc[window_size:].copy()
df_seq["reconstruction_error"] = mse

#determine a threshold for anomaly detection
threshold = np.percentile(
    df_seq[df_seq["anomaly"]==0]["reconstruction_error"],
    80
)

#classify anomalies based on the threshold
df_seq["predicted_anomaly"] = df_seq["reconstruction_error"] > threshold


#evaluate the model
from sklearn.metrics import classification_report
print(classification_report(df_seq["anomaly"], df_seq["predicted_anomaly"]))


#visualize the reconstruction error over time
import matplotlib.pyplot as plt

plt.figure(figsize=(14,5))
plt.plot(df_seq["reconstruction_error"])
plt.axhline(threshold, color="red")
plt.title("LSTM Reconstruction Error Over Time")
plt.show()