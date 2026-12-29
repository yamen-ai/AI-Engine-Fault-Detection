# AI-Based Real-Time Engine Fault Detection and Prediction Using LSTM Networks

An AI-powered engine monitoring prototype that uses deep learning and time-series analysis to detect engine fault types, predict upcoming faults, and identify anomalous operating patterns.

## Project Overview

This project explores the use of deep learning for engine fault monitoring and prediction. It combines LSTM-based models and autoencoder architectures with an interactive Streamlit dashboard.

The system processes engine-related time-series data, including RPM, engine temperature, and engine load, to analyze operating conditions and identify potential fault patterns.

**Important:** The dataset used in this project is synthetically generated using Python. The system is an experimental prototype and has not been validated on real industrial engine sensor data.

## Key Features

- **Fault Classification:** LSTM-based classification of engine operating conditions into five categories.
- **Next-Fault Prediction:** A sequential deep learning model that predicts the next fault category based on previous fault sequences.
- **Anomaly Detection:** Autoencoder and LSTM Autoencoder models for identifying unusual engine behavior through reconstruction errors.
- **Interactive Dashboard:** Streamlit-based interface for monitoring engine parameters and visualizing predictions.
- **Data Analysis:** Fault distribution, timeline analysis, fault transitions, and statistical visualizations.

## Fault Categories

The system works with five fault categories:

| Fault Type | Description |
|---|---|
| Normal | Normal operating condition |
| Overheat | Overheating-related fault pattern |
| Misfire | Engine misfire-related pattern |
| Load Surge | Sudden increase in engine load |
| Drift | Gradual deviation from normal operating behavior |

## System Architecture

The project consists of four main stages:

1. **Data Generation and Preprocessing:** Generate synthetic engine data and prepare time-series inputs.
2. **Model Training:** Train LSTM and autoencoder-based models.
3. **Fault Analysis and Prediction:** Classify current fault patterns, predict upcoming fault categories, and detect anomalies.
4. **Visualization:** Display monitoring results and analytical insights through an interactive dashboard.

## Technologies Used

- Python 3.11
- TensorFlow and Keras
- NumPy and Pandas
- Scikit-learn
- Streamlit
- Plotly
- Matplotlib
- Seaborn
- Joblib

## Project Structure

```text
.
├── ultimate_dashboard_v5.py
├── Fault Type Classification AI System.py
├── Autoencoder for Anomaly Detection.py
├── LSTM Autoencoder.py
├── engine_fault_multiclass_generator.py
├── engine_smart_fault_generator.py
├── next_fault_dataset.py
├── train_next_fault_model.py
├── test_next_fault_model.py
├── fault_analysis.py
├── fault_timeline.py
├── fault_transition.py
├── engine_fault_multiclass.csv
├── fault_lstm_model.h5
├── next_fault_predictor.h5
├── scaler.save
├── requirements.txt
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Dashboard

Start the Streamlit application:

```bash
streamlit run ultimate_dashboard_v5.py
```

The dashboard provides an interactive interface for engine monitoring, fault classification, prediction, and data visualization.

## Models

The project includes the following deep learning approaches:

- **LSTM Classifier:** Learns temporal patterns in engine operating data to classify fault categories.
- **LSTM Next-Fault Predictor:** Uses previous fault sequences to estimate the next fault category.
- **Autoencoder:** Identifies unusual operating patterns through reconstruction error.
- **LSTM Autoencoder:** Applies sequence-based reconstruction to time-series anomaly detection.

## Limitations and Future Work

The current implementation uses synthetic data, so its results should not be interpreted as evidence of performance on real engines.

Future improvements include:

- Training and evaluating the models on real engine sensor datasets.
- Improving generalization through independent test datasets.
- Applying explainable AI techniques such as SHAP or LIME.
- Integrating real-time sensor data and IoT communication.
- Deploying the monitoring system in an industrial environment.

## Author

**Yamen Alyan**

MSc in Computer Science Engineering  
Interested in Artificial Intelligence, Machine Learning, and Predictive Maintenance.