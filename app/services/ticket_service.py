import pandas as pd
import numpy as np
from app.models.model import load_model
import re

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

def predict_ticket(data: dict):
    # Clean the input text
    subject = clean_text(data.get("ticket_subject", ""))
    description = clean_text(data.get("ticket_description", ""))
    
    combined_text = subject + " " + description
    
    # Create DataFrame with 1 row
    input_data = pd.DataFrame([{
        "text_combined": combined_text,
        "product_module": data.get("product", "Unknown"),
        "customer_tier": data.get("customer_tier", "Unknown"),
        "priority": data.get("priority", "Unknown")
    }])
    
    # Get the saved model
    model = load_model()
    
    # Make a prediction
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    
    # Find the highest confidence score
    confidence_score = float(np.max(probabilities))
    
    return {
        "predicted_team": str(prediction),
        "confidence": confidence_score
    }
