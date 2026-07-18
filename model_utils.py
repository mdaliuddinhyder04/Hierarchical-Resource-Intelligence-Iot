import pandas as pd
import numpy as np
import joblib
import os
import base64
from io import BytesIO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

MODELS_DIR = 'models'


def parse_sensor_data(sensor_str):
    try:
        parts = sensor_str.split(',')
        temp = float(parts[0].split(':')[1].strip().replace('°C', ''))
        humidity = float(parts[1].split(':')[1].strip().replace('%', ''))
        return temp, humidity
    except:
        return 25.0, 50.0

def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    
    df[['Temperature', 'Humidity']] = df['Sensor_Data'].apply(
        lambda x: pd.Series(parse_sensor_data(x))
    )
    
    le_device = LabelEncoder()
    le_workload = LabelEncoder()
    le_tier = LabelEncoder()
    
    df['Device_ID_encoded'] = le_device.fit_transform(df['Device_ID'])
    df['Workload_Type_encoded'] = le_workload.fit_transform(df['Workload_Type'])
    df['Processing_Tier_encoded'] = le_tier.fit_transform(df['Processing_Tier'])
    
    joblib.dump(le_device, os.path.join(MODELS_DIR, 'le_device.pkl'))
    joblib.dump(le_workload, os.path.join(MODELS_DIR, 'le_workload.pkl'))
    joblib.dump(le_tier, os.path.join(MODELS_DIR, 'le_tier.pkl'))
    
    feature_columns = [
        'Device_ID_encoded', 'Workload_Type_encoded', 'Processing_Tier_encoded',
        'CPU_Usage(%)', 'Memory_Usage(MB)', 'Network_Latency(ms)', 
        'Jitter(ms)', 'Task_Execution_Time(ms)', 'Temperature', 'Humidity'
    ]
    
    X = df[feature_columns].values
    y_classification = df['Target'].values
    y_regression = df['Actual_Resource_Allocation(%)'].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))
    
    X_train, X_test, y_train_clf, y_test_clf, y_train_reg, y_test_reg = train_test_split(
        X_scaled, y_classification, y_regression, test_size=0.2, random_state=42
    )
    
    return X_train, X_test, y_train_clf, y_test_clf, y_train_reg, y_test_reg, feature_columns

def create_dqn_model(input_dim, output_dim, model_type='classifier'):
    model = keras.Sequential([
        layers.Dense(128, activation='relu', input_shape=(input_dim,)),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(output_dim, activation='softmax' if model_type == 'classifier' else 'linear')
    ])
    
    if model_type == 'classifier':
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    else:
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    return model




def create_bilstm_model(input_dim, output_dim, model_type='classifier'):

    model = keras.Sequential([
        layers.Bidirectional(
            layers.LSTM(128, return_sequences=True),
            input_shape=(input_dim, 1)
        ),

        layers.Dropout(0.3),

        layers.Bidirectional(
            layers.LSTM(64)
        ),

        layers.Dropout(0.2),

        layers.Dense(32, activation='relu'),

        layers.Dense(
            output_dim,
            activation='softmax' if model_type == 'classifier' else 'linear'
        )
    ])

    if model_type == 'classifier':
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
    else:
        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )

    return model
    

class Probablistic_Tao_Tree_Classifier:
    def __init__(self, n_estimators=None, max_depth=None, random_state=42):
        self.model = RandomForestClassifier(random_state=random_state)


    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):

        return self.model.predict_proba(X)

    def score(self, X, y):
        return self.model.score(X, y)

    def feature_importances_(self):
        return self.model.feature_importances_


class DQNClassifierWrapper:
    def __init__(self, input_dim):
        self.model = create_dqn_model(input_dim, 2, 'classifier')
        
    def fit(self, X, y):
        self.model.fit(X, y, epochs=50, batch_size=32, verbose=0, validation_split=0.1)
        return self
    
    def predict(self, X):
        predictions = self.model.predict(X, verbose=0)
        return np.argmax(predictions, axis=1)

class DQNRegressorWrapper:
    def __init__(self, input_dim):
        self.model = create_dqn_model(input_dim, 1, 'regressor')
        
    def fit(self, X, y):
        self.model.fit(X, y, epochs=50, batch_size=32, verbose=0, validation_split=0.1)
        return self
    
    def predict(self, X):
        predictions = self.model.predict(X, verbose=0)
        return predictions.flatten()



class BI_LSTMClassifierWrapper:
    def __init__(self, input_dim):
        self.model = create_bilstm_model(input_dim, 2, 'classifier')
        
    def fit(self, X, y):
        self.model.fit(X, y, epochs=50, batch_size=32, verbose=0, validation_split=0.1)
        return self
    
    def predict(self, X):
        predictions = self.model.predict(X, verbose=0)
        return np.argmax(predictions, axis=1)

class BI_LSTMRegressorWrapper:
    def __init__(self, input_dim):
        self.model = create_bilstm_model(input_dim, 1, 'regressor')
        
    def fit(self, X, y):
        self.model.fit(X, y, epochs=50, batch_size=32, verbose=0, validation_split=0.1)
        return self
    
    def predict(self, X):
        predictions = self.model.predict(X, verbose=0)
        return predictions.flatten()
        
class HybridBiLSTMEnsembleClassifier:
    def __init__(self, input_dim):
        self.dqn = BI_LSTMClassifierWrapper(input_dim)
        self.rf = Probablistic_Tao_Tree_Classifier()
    
    def fit(self, X, y):
        self.dqn.fit(X, y)
        self.rf.fit(X, y)
        return self
    
    def predict(self, X):
        dqn_pred = self.dqn.predict(X)
        rf_pred = self.rf.predict(X)
        combined = np.round((dqn_pred + rf_pred) / 2).astype(int)
        return combined

class Probablistic_Tao_Tree_Regressor:
    def __init__(self,  random_state=42):
        self.model = RandomForestRegressor(random_state=random_state)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_interval(self, X, quantile=0.95):
        # Simple probabilistic interval estimation
        all_preds = np.array([tree.predict(X) for tree in self.model.estimators_])
        lower = np.percentile(all_preds, (1-quantile)/2*100, axis=0)
        upper = np.percentile(all_preds, (1+quantile)/2*100, axis=0)
        return lower, upper

    def score(self, X, y):
        return self.model.score(X, y)

    def feature_importances_(self):
        return self.model.feature_importances_


class HybridBiLSTMEnsembleRegressor:
    def __init__(self, input_dim):
        self.dqn = BI_LSTMRegressorWrapper(input_dim)
        self.rf = Probablistic_Tao_Tree_Regressor()
    
    def fit(self, X, y):
        self.dqn.fit(X, y)
        self.rf.fit(X, y)
        return self
    
    def predict(self, X):
        dqn_pred = self.dqn.predict(X)
        rf_pred = self.rf.predict(X)
        combined = (dqn_pred + rf_pred) / 2
        return combined

def train_all_models(X_train, y_train, X_test, y_test, model_name, model_type, feature_names):
    input_dim = X_train.shape[1]
    
    if model_type == 'classifier':
        if model_name == 'DecisionTree':
            model = DecisionTreeClassifier(random_state=42, max_depth=2, min_samples_split=20, min_samples_leaf=10, criterion='entropy')
        elif model_name == 'RandomForest':
            model = RandomForestClassifier(random_state=42, n_estimators=5, max_depth=3, max_features=1, min_samples_leaf=8, bootstrap=False, criterion='entropy')
        elif model_name == 'GradientBoosting':
            model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        elif model_name == 'DQN':
            model = DQNClassifierWrapper(input_dim)
        elif model_name == 'Hybrid-BiLSTM-Ensemble':
            model = HybridBiLSTMEnsembleClassifier(input_dim)
    else:
        if model_name == 'DecisionTree':
            model = DecisionTreeRegressor(random_state=42, max_depth=2, min_samples_split=20, min_samples_leaf=10, criterion='squared_error')
        elif model_name == 'RandomForest':
            model = RandomForestRegressor(random_state=42, n_estimators=5, max_depth=3, max_features=1, min_samples_leaf=8, bootstrap=False, criterion='squared_error')
        elif model_name == 'GradientBoosting':
            model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        elif model_name == 'DQN':
            model = DQNRegressorWrapper(input_dim)
        elif model_name == 'Hybrid-BiLSTM-Ensemble':
            model = HybridBiLSTMEnsembleRegressor(input_dim)
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    model_path = os.path.join(MODELS_DIR, f'{model_name}_{model_type}.pkl')
    joblib.dump(model, model_path)
    
    return model, y_pred

def load_models(model_name, model_type):
    model_path = os.path.join(MODELS_DIR, f'{model_name}_{model_type}.pkl')
    return joblib.load(model_path)

def get_classification_metrics(y_true, y_pred, model_name):
    metrics = {
        'model_name': model_name,
        'accuracy': round(accuracy_score(y_true, y_pred) * 100, 2),
        'precision': round(precision_score(y_true, y_pred, average='weighted') * 100, 2),
        'recall': round(recall_score(y_true, y_pred, average='weighted') * 100, 2),
        'f1_score': round(f1_score(y_true, y_pred, average='weighted') * 100, 2),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
        'classification_report': classification_report(y_true, y_pred, target_names=['Non Optimal', 'Optimal'])
    }
    return metrics

def get_regression_metrics(y_true, y_pred, model_name):
    metrics = {
        'model_name': model_name,
        'mae': round(mean_absolute_error(y_true, y_pred), 4),
        'mse': round(mean_squared_error(y_true, y_pred), 4),
        'rmse': round(np.sqrt(mean_squared_error(y_true, y_pred)), 4),
        'r2_score': round(r2_score(y_true, y_pred), 4)
    }
    return metrics

def plot_to_base64(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight', dpi=100)
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.read()).decode()
    plt.close(fig)
    return f"data:image/png;base64,{image_base64}"

def generate_eda_plots(df):
    stats = {}
    
    stats['shape'] = df.shape
    stats['columns'] = df.columns.tolist()
    stats['dtypes'] = df.dtypes.astype(str).to_dict()
    stats['missing'] = df.isnull().sum().to_dict()
    stats['description'] = df.describe().to_dict()
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    df['Target'].value_counts().plot(kind='bar', ax=axes[0, 0], color=['#FFB6C1', '#FF69B4'])
    axes[0, 0].set_title('Target Distribution (Classification)', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Target (0: Non Optimal, 1: Optimal)')
    axes[0, 0].set_ylabel('Count')
    
    axes[0, 1].hist(df['Actual_Resource_Allocation(%)'], bins=30, color='#FFB6C1', edgecolor='black')
    axes[0, 1].set_title('Resource Allocation Distribution (Regression)', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Actual Resource Allocation (%)')
    axes[0, 1].set_ylabel('Frequency')
    
    df['Workload_Type'].value_counts().plot(kind='bar', ax=axes[1, 0], color='#FF69B4')
    axes[1, 0].set_title('Workload Type Distribution', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Workload Type')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    df['Processing_Tier'].value_counts().plot(kind='bar', ax=axes[1, 1], color='#FFB6C1')
    axes[1, 1].set_title('Processing Tier Distribution', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Processing Tier')
    axes[1, 1].set_ylabel('Count')
    
    plt.tight_layout()
    stats['distribution_plot'] = plot_to_base64(fig)
    
    numeric_cols = ['CPU_Usage(%)', 'Memory_Usage(MB)', 'Network_Latency(ms)', 
                    'Jitter(ms)', 'Task_Execution_Time(ms)', 'Actual_Resource_Allocation(%)']
    
    fig, ax = plt.subplots(figsize=(12, 10))
    correlation_matrix = df[numeric_cols].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='RdPu', center=0, ax=ax, 
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    ax.set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    stats['correlation_plot'] = plot_to_base64(fig)
    
    return stats

def generate_classification_plots(y_true, y_pred, model_name):
    plots = {}
    
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdPu', cbar=True, ax=ax,
                xticklabels=['Non Optimal', 'Optimal'],
                yticklabels=['Non Optimal', 'Optimal'])
    ax.set_title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    plots['confusion_matrix'] = plot_to_base64(fig)
    
    return plots

def generate_regression_plots(y_true, y_pred, model_name):
    plots = {}
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(y_true, y_pred, alpha=0.6, color='#FF69B4', edgecolors='black', linewidth=0.5)
    ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 
            'k--', lw=2, label='Perfect Prediction')
    ax.set_xlabel('Actual Resource Allocation (%)', fontsize=12)
    ax.set_ylabel('Predicted Resource Allocation (%)', fontsize=12)
    ax.set_title(f'Scatter Plot: Actual vs Predicted - {model_name}', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plots['scatter_plot'] = plot_to_base64(fig)
    
    return plots

def predict_single(input_data, clf_name, reg_name):
    le_device = joblib.load(os.path.join(MODELS_DIR, 'le_device.pkl'))
    le_workload = joblib.load(os.path.join(MODELS_DIR, 'le_workload.pkl'))
    le_tier = joblib.load(os.path.join(MODELS_DIR, 'le_tier.pkl'))
    scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
    
    temp, humidity = parse_sensor_data(input_data['Sensor_Data'])
    
    device_encoded = le_device.transform([input_data['Device_ID']])[0]
    workload_encoded = le_workload.transform([input_data['Workload_Type']])[0]
    tier_encoded = le_tier.transform([input_data['Processing_Tier']])[0]
    
    features = np.array([[
        device_encoded,
        workload_encoded,
        tier_encoded,
        input_data['CPU_Usage(%)'],
        input_data['Memory_Usage(MB)'],
        input_data['Network_Latency(ms)'],
        input_data['Jitter(ms)'],
        input_data['Task_Execution_Time(ms)'],
        temp,
        humidity
    ]])
    
    features_scaled = scaler.transform(features)
    
    clf_model = load_models(clf_name, 'classifier')
    reg_model = load_models(reg_name, 'regressor')
    
    clf_prediction = clf_model.predict(features_scaled)[0]
    reg_prediction = reg_model.predict(features_scaled)[0]
    
    return clf_prediction, reg_prediction

def predict_batch(df, clf_name, reg_name):
    le_device = joblib.load(os.path.join(MODELS_DIR, 'le_device.pkl'))
    le_workload = joblib.load(os.path.join(MODELS_DIR, 'le_workload.pkl'))
    le_tier = joblib.load(os.path.join(MODELS_DIR, 'le_tier.pkl'))
    scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
    
    df[['Temperature', 'Humidity']] = df['Sensor_Data'].apply(
        lambda x: pd.Series(parse_sensor_data(x))
    )
    
    df['Device_ID_encoded'] = le_device.transform(df['Device_ID'])
    df['Workload_Type_encoded'] = le_workload.transform(df['Workload_Type'])
    df['Processing_Tier_encoded'] = le_tier.transform(df['Processing_Tier'])
    
    feature_columns = [
        'Device_ID_encoded', 'Workload_Type_encoded', 'Processing_Tier_encoded',
        'CPU_Usage(%)', 'Memory_Usage(MB)', 'Network_Latency(ms)', 
        'Jitter(ms)', 'Task_Execution_Time(ms)', 'Temperature', 'Humidity'
    ]
    
    X = df[feature_columns].values
    X_scaled = scaler.transform(X)
    
    clf_model = load_models(clf_name, 'classifier')
    reg_model = load_models(reg_name, 'regressor')
    
    clf_predictions = clf_model.predict(X_scaled)
    reg_predictions = reg_model.predict(X_scaled)
    
    return clf_predictions, reg_predictions
