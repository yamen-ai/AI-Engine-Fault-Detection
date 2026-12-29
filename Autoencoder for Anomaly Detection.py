import pandas as pd
import numpy as np
df = pd.read_csv("engine_smart_fault_data.csv")
df.head()
#train the autoencoder only on normal data
normal_data = df[df["anomaly"] == 0]
# choose features but without the anomaly and time labels
X_normal = normal_data[["rpm", "engine_temperature", "engine_load"]]
#scale the data for better performance of the autoencoder
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_normal)

#build the autoencoder model
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

input_dim = X_scaled.shape[1]

input_layer = Input(shape=(input_dim,))
encoded = Dense(16, activation="relu")(input_layer)
encoded = Dense(8, activation="relu")(encoded)

decoded = Dense(16, activation="relu")(encoded)
decoded = Dense(input_dim, activation="linear")(decoded)

autoencoder = Model(inputs=input_layer, outputs=decoded)
autoencoder.compile(optimizer="adam", loss="mse")

autoencoder.summary()


#train the autoencoder
history = autoencoder.fit(
    X_scaled, X_scaled,
    epochs=50,
    batch_size=32,
    shuffle=True,
    validation_split=0.2
)



#calculate reconstruction error on the normal data
X_all = df[["rpm", "engine_temperature", "engine_load"]]
X_all_scaled = scaler.transform(X_all)

reconstructions = autoencoder.predict(X_all_scaled)

mse = np.mean(np.power(X_all_scaled - reconstructions, 2), axis=1)
df["reconstruction_error"] = mse

#determine a threshold for anomaly detection
threshold = np.percentile(df[df["anomaly"] == 0]["reconstruction_error"], 95)
print("Threshold:", threshold)


#classify anomalies based on the threshold
df["predicted_anomaly"] = df["reconstruction_error"] > threshold

#evaluate the model
from sklearn.metrics import classification_report

print(classification_report(df["anomaly"], df["predicted_anomaly"]))


#visualize the reconstruction error distribution
import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))
plt.hist(df["reconstruction_error"], bins=50)
plt.axvline(threshold, color='r')
plt.title("Reconstruction Error Distribution")
plt.show()

