import joblib
import os

current_folder = os.path.dirname(os.path.dirname(__file__))
MODEL_FILE = os.path.join(current_folder, "models", "ticket_model.pkl")

def load_model():
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Cannot find the model file at {MODEL_FILE}")
    
    return joblib.load(MODEL_FILE)
