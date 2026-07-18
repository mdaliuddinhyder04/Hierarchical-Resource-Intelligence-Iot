from flask import Flask, render_template, request, jsonify, session
import pandas as pd
import numpy as np
import os
import json
from model_utils import (
    load_and_preprocess_data,
    train_all_models,
    load_models,
    predict_single,
    predict_batch,
    get_classification_metrics,
    get_regression_metrics,
    generate_eda_plots,
    generate_classification_plots,
    generate_regression_plots
)

app = Flask(__name__)
app.secret_key = os.environ.get('SESSION_SECRET', 'dev-secret-key-change-in-production')

DATASET_PATH = 'data/dataset.csv'
MODELS_DIR = 'models'

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/eda')
def eda():
    df = pd.read_csv(DATASET_PATH)
    eda_stats = generate_eda_plots(df)
    return render_template('eda.html', stats=eda_stats)

@app.route('/offloading_train', methods=['GET', 'POST'])
def offloading_train():
    if request.method == 'POST':
        classifiers_to_use = request.form.getlist('classifiers')
        
        if not classifiers_to_use:
            return render_template('offloading_train.html', 
                                 error="Please select at least one classifier")
        
        X_train, X_test, y_train_clf, y_test_clf, _, _, feature_names = load_and_preprocess_data(DATASET_PATH)
        
        results = {}
        for clf_name in classifiers_to_use:
            model_path = os.path.join(MODELS_DIR, f'{clf_name}_classifier.pkl')
            
            if os.path.exists(model_path):
                clf_model = load_models(clf_name, 'classifier')
                y_pred = clf_model.predict(X_test)
            else:
                clf_model, y_pred = train_all_models(
                    X_train, y_train_clf, X_test, y_test_clf, 
                    clf_name, 'classifier', feature_names
                )
            
            metrics = get_classification_metrics(y_test_clf, y_pred, clf_name)
            plots = generate_classification_plots(y_test_clf, y_pred, clf_name)
            results[clf_name] = {'metrics': metrics, 'plots': plots}
        
        return render_template('offloading_train.html', results=results)
    
    available_classifiers = [
        'DecisionTree', 'RandomForest', 'GradientBoosting',
        'DQN', 'Hybrid-BiLSTM-Ensemble'
    ]
    return render_template('offloading_train.html', classifiers=available_classifiers)

@app.route('/resource_allocation', methods=['GET', 'POST'])
def resource_allocation():
    if request.method == 'POST':
        regressors_to_use = request.form.getlist('regressors')
        
        if not regressors_to_use:
            return render_template('resource_allocation.html', 
                                 error="Please select at least one regressor")
        
        X_train, X_test, _, _, y_train_reg, y_test_reg, feature_names = load_and_preprocess_data(DATASET_PATH)
        
        results = {}
        for reg_name in regressors_to_use:
            model_path = os.path.join(MODELS_DIR, f'{reg_name}_regressor.pkl')
            
            if os.path.exists(model_path):
                reg_model = load_models(reg_name, 'regressor')
                y_pred = reg_model.predict(X_test)
            else:
                reg_model, y_pred = train_all_models(
                    X_train, y_train_reg, X_test, y_test_reg, 
                    reg_name, 'regressor', feature_names
                )
            
            metrics = get_regression_metrics(y_test_reg, y_pred, reg_name)
            plots = generate_regression_plots(y_test_reg, y_pred, reg_name)
            results[reg_name] = {'metrics': metrics, 'plots': plots}
        
        return render_template('resource_allocation.html', results=results)
    
    available_regressors = [
        'DecisionTree', 'RandomForest', 'GradientBoosting',
        'DQN', 'Hybrid-BiLSTM-Ensemble'
    ]
    return render_template('resource_allocation.html', regressors=available_regressors)

@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    if request.method == 'POST':
        prediction_type = request.form.get('prediction_type')
        
        if prediction_type == 'single':
            input_data = {
                'Device_ID': request.form.get('Device_ID'),
                'Sensor_Data': request.form.get('Sensor_Data'),
                'Workload_Type': request.form.get('Workload_Type'),
                'Processing_Tier': request.form.get('Processing_Tier'),
                'CPU_Usage(%)': float(request.form.get('CPU_Usage')),
                'Memory_Usage(MB)': float(request.form.get('Memory_Usage')),
                'Network_Latency(ms)': float(request.form.get('Network_Latency')),
                'Jitter(ms)': float(request.form.get('Jitter')),
                'Task_Execution_Time(ms)': float(request.form.get('Task_Execution_Time'))
            }
            
            clf_name = request.form.get('classifier')
            reg_name = request.form.get('regressor')
            
            clf_prediction, reg_prediction = predict_single(input_data, clf_name, reg_name)
            
            return render_template('prediction.html', 
                                 single_result={
                                     'classification': 'Optimal' if clf_prediction == 1 else 'Non Optimal',
                                     'regression': round(reg_prediction, 2),
                                     'classifier_used': clf_name,
                                     'regressor_used': reg_name
                                 },
                                 classifiers=get_available_classifiers(),
                                 regressors=get_available_regressors(),
                                 workload_types=get_workload_types(),
                                 processing_tiers=get_processing_tiers())
        
        elif prediction_type == 'batch':
            if 'batch_file' not in request.files:
                return render_template('prediction.html', 
                                     error="No file uploaded",
                                     classifiers=get_available_classifiers(),
                                     regressors=get_available_regressors(),
                                     workload_types=get_workload_types(),
                                     processing_tiers=get_processing_tiers())
            
            file = request.files['batch_file']
            clf_name = request.form.get('batch_classifier')
            reg_name = request.form.get('batch_regressor')
            
            if file.filename.endswith('.csv'):
                batch_df = pd.read_csv(file)
                clf_predictions, reg_predictions = predict_batch(batch_df, clf_name, reg_name)
                
                batch_df['Predicted_Target'] = clf_predictions
                batch_df['Predicted_Target_Label'] = batch_df['Predicted_Target'].apply(
                    lambda x: 'Optimal' if x == 1 else 'Non Optimal'
                )
                batch_df['Predicted_Resource_Allocation(%)'] = reg_predictions.round(2)
                
                batch_results = batch_df.to_dict('records')
                
                return render_template('prediction.html', 
                                     batch_results=batch_results,
                                     classifiers=get_available_classifiers(),
                                     regressors=get_available_regressors(),
                                     workload_types=get_workload_types(),
                                     processing_tiers=get_processing_tiers())
    
    return render_template('prediction.html', 
                         classifiers=get_available_classifiers(),
                         regressors=get_available_regressors(),
                         workload_types=get_workload_types(),
                         processing_tiers=get_processing_tiers())

def get_available_classifiers():
    classifiers = ['DecisionTree', 'RandomForest', 'GradientBoosting', 'DQN','Hybrid-BiLSTM-Ensemble']
    return [clf for clf in classifiers if os.path.exists(os.path.join(MODELS_DIR, f'{clf}_classifier.pkl'))]

def get_available_regressors():
    regressors = ['DecisionTree', 'RandomForest', 'GradientBoosting', 'DQN', 'Hybrid-BiLSTM-Ensemble']
    return [reg for reg in regressors if os.path.exists(os.path.join(MODELS_DIR, f'{reg}_regressor.pkl'))]

def get_workload_types():
    df = pd.read_csv(DATASET_PATH)
    return sorted(df['Workload_Type'].unique().tolist())

def get_processing_tiers():
    df = pd.read_csv(DATASET_PATH)
    return sorted(df['Processing_Tier'].unique().tolist())

if __name__ == '__main__':
    os.makedirs(MODELS_DIR, exist_ok=True)
    app.run(host='0.0.0.0', port=5000, debug=True)
