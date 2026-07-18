# 🌐 Hierarchical Resource Intelligence for Multi-Tier IoT Allocation

<p align="center">
  <b>AI-Powered Multi-Tier IoT Resource Allocation & Prediction Platform</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-Flask-blue">
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange">
  <img src="https://img.shields.io/badge/Deep%20Learning-TensorFlow-red">
  <img src="https://img.shields.io/badge/IoT-Resource%20Allocation-green">
  <img src="https://img.shields.io/badge/Hybrid-BiLSTM%20Ensemble-purple">
</p>

---

# 📖 Overview

Hierarchical Resource Intelligence for Multi-Tier IoT Allocation is an intelligent machine learning and deep learning platform designed to optimize resource allocation across Cloud, Edge, and IoT environments.

The system predicts the optimal processing tier for incoming workloads while simultaneously estimating the required resource allocation percentage. By combining multiple Machine Learning models with a Hybrid BiLSTM Ensemble architecture, the platform improves prediction accuracy, resource utilization, and overall system efficiency.

A Flask-based web application enables Exploratory Data Analysis (EDA), model training, single prediction, and batch prediction through an intuitive user interface.

---

# ✨ Key Features

## ⚡ Intelligent Resource Allocation

- Predicts optimal processing tier
- Estimates resource allocation percentage
- Supports heterogeneous IoT workloads
- Intelligent workload classification

---

## 🤖 Machine Learning Models

- Decision Tree CART
- Random Forest CART
- Gradient Boosting CART
- Deep Neural Network (DQN)
- Hybrid BiLSTM Ensemble (HBEL)

---

## 📊 Exploratory Data Analysis

- Statistical summaries
- Feature distributions
- Correlation analysis
- Workload visualization
- Processing tier analysis

---

## 📈 Prediction Modes

- Single Prediction
- Batch CSV Prediction
- Classification Prediction
- Resource Allocation Prediction

---

## 📉 Performance Evaluation

Classification Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

Regression Metrics

- MAE
- MSE
- RMSE
- R² Score

---

# 🧠 Hybrid BiLSTM Ensemble Architecture

The proposed Hybrid BiLSTM Ensemble (HBEL) combines Machine Learning and Deep Learning to improve intelligent IoT resource management.

### 📌 Data Preprocessing

- Data Cleaning
- Label Encoding
- Feature Scaling
- Feature Selection

---

### 📌 Classification Models

- Decision Tree
- Random Forest
- Gradient Boosting
- DQN
- Hybrid BiLSTM Ensemble

Predicts

- Optimal Allocation
- Non-Optimal Allocation

---

### 📌 Regression Models

Predicts

- Resource Allocation Percentage

using

- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- DQN Regressor
- Hybrid BiLSTM Ensemble Regressor

---

### 🎯 Final Output

The platform simultaneously predicts

- Optimal Processing Tier
- Resource Allocation Ratio

while comparing the performance of all implemented models.

---

# 🏗️ System Architecture

```text
IoT Device Data
        │
        ▼
Dataset Loading
        │
        ▼
Data Preprocessing
 │
 ├── Label Encoding
 ├── Feature Scaling
 ├── Feature Selection
 │
 ▼
Parallel Learning Pipeline
 │
 ├── Decision Tree
 ├── Random Forest
 ├── Gradient Boosting
 ├── DQN
 └── Hybrid BiLSTM Ensemble
 │
 ▼
Classification
&
Regression
 │
 ▼
Prediction Dashboard
```

---

# ⚙️ Tech Stack

## Backend

- Python
- Flask

## Machine Learning

- Scikit-Learn
- Decision Tree
- Random Forest
- Gradient Boosting

## Deep Learning

- TensorFlow
- Keras
- BiLSTM

## Data Processing

- Pandas
- NumPy

## Frontend

- HTML5
- CSS3
- JavaScript

---

# 📂 Project Structure

```text
Hierarchical-Resource-Intelligence-Iot
│
├── app.py
├── model_utils.py
├── requirements.txt
│
├── data
│   ├── dataset.csv
│   └── Test_Data.csv
│
├── models
│   ├── DecisionTree Models
│   ├── RandomForest Models
│   ├── GradientBoosting Models
│   ├── DQN Models
│   ├── Hybrid-BiLSTM-Ensemble Models
│   └── Preprocessing Objects
│
├── templates
│   ├── Home
│   ├── EDA
│   ├── Prediction
│   ├── Resource Allocation
│   └── Batch Prediction
│
└── static
    └── CSS
```

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/mdaliuddinhyder04/Hierarchical-Resource-Intelligence-Iot.git

cd Hierarchical-Resource-Intelligence-Iot
```

---

## Create Virtual Environment

```bash
python -m venv venv
```

### Activate

Windows

```bash
venv\Scripts\activate
```

Linux/macOS

```bash
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Application

```bash
python app.py
```

---

## Open Browser

```
http://127.0.0.1:5000
```

---

# 🌐 Application Modules

- 🏠 Home
- 📊 EDA Dashboard
- ⚙️ Offloading Model Training
- 📈 Resource Allocation Training
- 🎯 Single Prediction
- 📂 Batch Prediction

---

# 📊 Dataset Features

The prediction models utilize multiple IoT and network parameters, including:

- Device ID
- Workload Type
- Processing Tier
- CPU Usage
- Memory Usage
- Network Latency
- Jitter
- Bandwidth
- Task Execution Time
- Sensor Data
- Resource Allocation

---

# 📈 Model Evaluation

Classification

- Accuracy
- Precision
- Recall
- F1 Score

Regression

- MAE
- MSE
- RMSE
- R² Score

The Hybrid BiLSTM Ensemble model consistently achieved superior performance compared to the baseline Machine Learning models by effectively capturing complex feature relationships and improving prediction robustness. :contentReference[oaicite:0]{index=0}

---

# 🌍 Applications

- Smart Cities
- Industrial IoT
- Edge Computing
- Cloud Computing
- Smart Healthcare
- Smart Manufacturing
- Intelligent Resource Scheduling
- Distributed Computing
- IoT Infrastructure Management

---

# 🔮 Future Enhancements

- Real-Time IoT Sensor Integration
- Edge Device Deployment
- Docker Support
- Kubernetes Deployment
- MQTT Integration
- Cloud Deployment (AWS/Azure/GCP)
- Explainable AI (XAI)
- Real-Time Monitoring Dashboard
- Model Auto-Retraining
- Database Integration (MySQL/PostgreSQL)

---

# 📄 Research Publication

**Hierarchical Resource Intelligence for Multi-Tier IoT Allocation Classification and Resource Ratio Prediction**

Published in the **International Journal of Information and Electronics Engineering (IJIEE)**.

🔗 https://www.ijiee.org/index.php/ijiee/article/view/1185

---

# 🎓 Learning Outcomes

This project demonstrates

- Machine Learning
- Deep Learning
- Flask Web Development
- Model Deployment
- Classification
- Regression
- Ensemble Learning
- IoT Resource Management
- Data Analytics
- Predictive Modeling
- Feature Engineering
- End-to-End AI System Development

---

# 👨‍💻 Author

**Mohammed Aliuddin Hyder**

📧 mohammedaliuddinhyder04@gmail.com

🌐 GitHub: https://github.com/mdaliuddinhyder04

💼 LinkedIn: https://www.linkedin.com/in/mdaliuddinhyder04

---

# ⭐ Support

If you found this project useful, please consider giving it a ⭐ on GitHub.

Your support encourages further work in AI, Machine Learning, Deep Learning, IoT, and Intelligent Resource Management.
