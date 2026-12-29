import pandas as pd
import numpy as np


df = pd.read_csv("engine_fault_multiclass.csv")
#convert fault_type to numerical labels
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

df["fault_label"] = le.fit_transform(df["fault_type"])

#time series windowing
def create_sequences(X,y,window):
    xs=[]
    ys=[]
    for i in range(len(X)-window):
        xs.append(X[i:i+window])
        ys.append(y[i+window])
    return np.array(xs),np.array(ys)

#scale features
from sklearn.preprocessing import StandardScaler

features = df[["rpm","engine_temperature","engine_load"]]
scaler = StandardScaler()
scaled = scaler.fit_transform(features)
#create sequences 
window=25
X_seq,y_seq = create_sequences(scaled, df["fault_label"].values, window)

#build LSTM classifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM,Dense,Dropout

model = Sequential()

model.add(LSTM(64,input_shape=(window,3)))
model.add(Dropout(0.3))
model.add(Dense(32,activation="relu"))
model.add(Dense(5,activation="softmax"))

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()

#train the model
history = model.fit(
    X_seq,
    y_seq,
    epochs=30,
    batch_size=32,
    validation_split=0.1
)
#save the model and scaler
import joblib
model.save("fault_lstm_model.h5")
joblib.dump(scaler, "scaler.save")
#evaluate the model
pred = model.predict(X_seq)
pred_classes = pred.argmax(axis=1)

from sklearn.metrics import classification_report
print(classification_report(y_seq,pred_classes))

#confusion matrix
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_seq, pred_classes)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Fault Classification Confusion Matrix")
plt.show()
