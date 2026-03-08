import pandas as pd
import re
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

def clean_data(data):
    # Remove hidden info (PII)
    columns_to_remove = ['ticket_id', 'customer_name', 'customer_email', 'customer_phone']
    data.drop(columns=columns_to_remove, inplace=True, errors='ignore')
    
    # Handle missing values: Text -> empty string
    data['ticket_subject'] = data['ticket_subject'].fillna('')
    data['ticket_body'] = data['ticket_body'].fillna('')
    
    # Handle missing values: Categorical -> 'Unknown'
    data['product_module'] = data['product_module'].fillna('Unknown')
    data['customer_tier'] = data['customer_tier'].fillna('Unknown')
    data['priority'] = data['priority'].fillna('Unknown')
    
    return data

def prepare_features(data):
    # Combine subject + body
    data['text_combined'] = data['ticket_subject'] + " " + data['ticket_body']
    # Clean the combined text
    data['text_combined'] = data['text_combined'].apply(clean_text)
    
    # Create the tool to process data
    preprocessor = ColumnTransformer(
        transformers=[
            ('text', TfidfVectorizer(max_features=5000), 'text_combined'),
            ('categories', OneHotEncoder(handle_unknown='ignore'), ['product_module', 'customer_tier', 'priority'])
        ]
    )
    
    return data, preprocessor

def get_model_choices():
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    return models

def evaluate_model_performance(y_test, prediction):
    return {
        "accuracy": accuracy_score(y_test, prediction),
        "f1_score": f1_score(y_test, prediction, average='weighted'),
        "precision_per_class": precision_score(y_test, prediction, average=None).tolist(),
        "recall_per_class": recall_score(y_test, prediction, average=None).tolist(),
        "confusion_matrix": confusion_matrix(y_test, prediction).tolist()
    }

def train_models(data, preprocessor, models):
    # Split data: 70% Train, 30% Test
    X = data[['text_combined', 'product_module', 'customer_tier', 'priority']]
    y = data['assigned_team']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    best_score = 0
    best_model_name = ""
    best_pipeline = None
    best_results = {}
    all_results = {}
    
    for model_name, model in models.items():
        print(f"Training {model_name}...")
        
        # Create pipeline: Preprocess -> Model
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Test
        prediction = pipeline.predict(X_test)
        
        # Compare
        results = evaluate_model_performance(y_test, prediction)
        
        all_results[model_name] = results
        print(f"{model_name} Accuracy: {results['accuracy']:.4f}")
        
        # Select best model
        total_score = results['accuracy'] + results['f1_score']
        if total_score > best_score:
            best_score = total_score
            best_model_name = model_name
            best_pipeline = pipeline
            best_results = results
            best_results['classes'] = y.unique().tolist()
            
    return best_model_name, best_score, best_results, all_results, best_pipeline

def train_and_save_model():
    # Setup paths
    current_folder = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    data_path = os.path.join(current_folder, "data", "customer_tickets.csv")
    model_folder = os.path.join(current_folder, "app", "models")
    
    # Load Data
    print("Reading data...")
    raw_data = pd.read_csv(data_path)
    
    # Run Steps
    data_clean = clean_data(raw_data)
    data_ready, preprocessor = prepare_features(data_clean)
    my_models = get_model_choices()
    
    # Train and Select Best
    best_name, best_score, best_eval, all_evals, best_pipeline = train_models(
        data_ready, preprocessor, my_models
    )
    
    # Save Best Model
    print(f"Best Model is: {best_name}")
    
    if not os.path.exists(model_folder):
        os.makedirs(model_folder)
        
    save_path = os.path.join(model_folder, "ticket_model.pkl")
    joblib.dump(best_pipeline, save_path)
    print(f"Saved model to {save_path}")
    
    return best_name, best_score, best_eval, all_evals

if __name__ == "__main__":
    train_and_save_model()
