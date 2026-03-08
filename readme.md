# Customer Support Ticket Routing AI

This repository contains a FastAPI-based machine learning service designed to automatically route customer support tickets to the appropriate team based on ticket content and metadata.

## Table of Contents

- [Overview](#overview)
- [Architecture & Tech Stack](#architecture--tech-stack)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Data Flow & Logic](#data-flow--logic)
  - [1. Data Processing & Model Training Pattern](#1-data-processing--model-training-pattern)
  - [2. Ticket Prediction & Routing Pattern](#2-ticket-prediction--routing-pattern)
- [API Endpoints](#api-endpoints)
- [Setup & Installation](#setup--installation)

---

## Overview

The **Ticket Routing AI** system analyzes incoming customer support requests (including subject, body/description, product module, customer tier, and priority) to predict the best-suited support team to handle the ticket. It includes capabilities to train the model directly via an API endpoint, compare model performances, and persistently save the most effective model for real-time inference.

## Architecture & Tech Stack

- **Framework**: FastAPI (for building the robust REST API backend)
- **Machine Learning**: `scikit-learn` (for data pipelines, preprocessing, and model training)
- **Data Manipulation**: `pandas`, `numpy`
- **Serialization**: `joblib` (for saving and loading the trained ML pipeline)
- **Server**: `uvicorn` (ASGI web server)

## Project Structure

```text
CustomerSupportTicketRouting/
│
├── app/
│   ├── api/
│   │   └── routes/             # FastAPI endpoint definitions
│   │       ├── predict.py      # /predict endpoint
│   │       └── train.py        # /train endpoint
│   ├── core/
│   │   └── train_model.py      # Core data preparation and ML training logic
│   ├── models/
│   │   ├── model.py            # Utility to load the saved joblib model
│   │   ├── schemas.py          # Pydantic schemas for API requests & responses
│   │   └── ticket_model.pkl    # Serialized ML pipeline (generated post-training)
│   ├── services/
│   │   └── ticket_service.py   # Prediction logic handling incoming API data
│   └── main.py                 # FastAPI application instantiation and router assembly
│
├── data/
│   └── customer_tickets.csv    # Historical ticket dataset for training
│
├── notebooks/
│   └── ticket_routing.ipynb    # Jupyter notebook for EDA and experimental modeling
│
├── requirements.txt            # Python dependencies
└── readme.md                   # Project documentation (this file)
```

---

## Dataset

The training dataset (`data/customer_tickets.csv`) contains **50,000** historical customer support tickets with the following schema:

| Column | Type | Description |
|---|---|---|
| `ticket_id` | string | Unique ticket identifier (removed as PII during training) |
| `customer_name` | string | Customer name (removed as PII during training) |
| `customer_email` | string | Customer email (removed as PII during training) |
| `customer_phone` | string | Customer phone (removed as PII during training) |
| `ticket_subject` | string | Short subject line of the ticket |
| `ticket_body` | string | Full description of the issue |
| `product_module` | categorical | Product area: `Analytics`, `Billing`, `CRM`, `MobileApp` |
| `customer_tier` | categorical | Customer tier: `Gold`, `Platinum`, `Silver` |
| `priority` | categorical | Ticket priority: `P0`, `P1`, `P2` |
| `assigned_team` | categorical | **Target label** — team to route to: `Billing`, `Operations`, `Support`, `Technical` |

---

## Data Flow & Logic

The application features a full machine-learning lifecycle embedded within two primary workflows: **Model Training** and **Ticket Prediction**.

### 1. Data Processing & Model Training Pattern

Initiated by the `/train` endpoint (or running `train_model.py` directly), the system executes `app.core.train_model.train_and_save_model()`:

1. **Data Ingestion**: Reads `data/customer_tickets.csv` into a pandas DataFrame.
2. **Data Cleaning** (`clean_data`):
   - Drops PII columns: `ticket_id`, `customer_name`, `customer_email`, `customer_phone`.
   - Imputes missing text values (`ticket_subject`, `ticket_body`) with empty strings.
   - Imputes missing categorical values (`product_module`, `customer_tier`, `priority`) with `'Unknown'`.
3. **Feature Engineering** (`prepare_features`):
   - Concatenates `ticket_subject` and `ticket_body` into a single `text_combined` column.
   - Cleans combined text: lowercases, strips URLs (`http\S+`), removes non-alphabetic characters.
   - Builds a `ColumnTransformer` preprocessor with two branches:
     - **`text`**: `TfidfVectorizer(max_features=5000)` on `text_combined`.
     - **`categories`**: `OneHotEncoder(handle_unknown='ignore')` on `['product_module', 'customer_tier', 'priority']`.
4. **Model Training & Selection** (`train_models`):
   - Splits data: **70% train / 30% test** (stratified by `random_state=42`).
   - Trains two scikit-learn `Pipeline` objects (preprocessor → classifier):
     - **Logistic Regression**: `max_iter=1000, random_state=42`
     - **Random Forest**: `n_estimators=100, random_state=42`
   - Evaluates each model: `accuracy`, `weighted f1_score`, `precision_per_class`, `recall_per_class`, `confusion_matrix`.
   - Selects the best model by **combined score** = `accuracy + f1_score`.
5. **Serialization**: Saves the best-performing `Pipeline` (preprocessor + classifier) to `app/models/ticket_model.pkl` using `joblib`.

**Training call chain:**

```
POST /train
  └─ train.py → train_and_save_model()
       ├─ pd.read_csv(data/customer_tickets.csv)
       ├─ clean_data()          # PII removal + null imputation
       ├─ prepare_features()    # text concat + ColumnTransformer
       ├─ get_model_choices()   # LogReg + RandomForest definitions
       ├─ train_models()        # fit, predict, evaluate, select best
       └─ joblib.dump(best_pipeline, ticket_model.pkl)
```

### 2. Ticket Prediction & Routing Pattern

Initiated by the `/predict` endpoint, the system logic resides in `app.services.ticket_service.predict_ticket()`:

1. **Request Payload**: Receives a JSON object with `ticket_subject`, `ticket_description`, `product`, `customer_tier`, and `priority`.
2. **Preprocessing**:
   - Applies `clean_text()`: lowercase, strip URLs, strip non-alphabetic characters.
   - Concatenates cleaned subject + description into `text_combined`.
   - Maps `product` → `product_module` for consistency with training features.
   - Constructs a single-row `pd.DataFrame` with columns `text_combined`, `product_module`, `customer_tier`, `priority`.
3. **Model Inference**:
   - Loads `ticket_model.pkl` via `joblib.load()`.
   - Runs `pipeline.predict()` to get the predicted `assigned_team`.
   - Runs `pipeline.predict_proba()` and takes `np.max()` to get the confidence score.
4. **Response**: Returns `{"predicted_team": "...", "confidence": 0.XX}`.

**Prediction call chain:**

```
POST /predict  { ticket_subject, ticket_description, product, customer_tier, priority }
  └─ predict.py → predict_ticket(data)
       ├─ clean_text(subject) + clean_text(description) → text_combined
       ├─ build single-row DataFrame
       ├─ load_model() → joblib.load(ticket_model.pkl)
       ├─ pipeline.predict(input_data)   → predicted_team
       └─ pipeline.predict_proba(input_data) → confidence
```

---

## API Endpoints

### 1. Root

- **GET** `/`
- **Description**: Health check endpoint.
- **Response**:
  ```json
  {"status": "Ticket Routing AI is running!"}
  ```

### 2. Predict Team

- **POST** `/predict`
- **Description**: Returns the appropriate team to route the given ticket to based on learned parameters.
- **Request Body** (JSON):
  ```json
  {
    "ticket_subject": "Cannot access my account",
    "ticket_description": "I get an error when trying to log in after the update.",
    "product": "CRM",
    "customer_tier": "Gold",
    "priority": "P1"
  }
  ```
  **Valid field values:**
  - `product`: `Analytics` | `Billing` | `CRM` | `MobileApp`
  - `customer_tier`: `Gold` | `Platinum` | `Silver`
  - `priority`: `P0` | `P1` | `P2`

- **Response** (JSON):
  ```json
  {
    "predicted_team": "Technical",
    "confidence": 0.892
  }
  ```
  **Possible `predicted_team` values**: `Billing` | `Operations` | `Support` | `Technical`

### 3. Retrain Model

- **POST** `/train`
- **Description**: Triggers a complete retraining of the ML models using `data/customer_tickets.csv`, automatically compares Logistic Regression and Random Forest, and saves the best-performing model.
- **Response** (JSON):
  ```json
  {
    "message": "Training finished!",
    "best_model": "Logistic Regression",
    "both_models_evaluation": {
      "Logistic Regression": {
        "accuracy": 0.9412,
        "f1_score": 0.9410,
        "precision_per_class": [0.94, 0.93, 0.95, 0.94],
        "recall_per_class": [0.93, 0.94, 0.95, 0.93],
        "confusion_matrix": [[...], [...], [...], [...]]
      },
      "Random Forest": {
        "accuracy": 0.9350,
        "f1_score": 0.9348,
        "precision_per_class": [...],
        "recall_per_class": [...],
        "confusion_matrix": [[...], [...], [...], [...]]
      }
    }
  }
  ```

---

## Setup & Installation

1. **Create a Virtual Environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the Initial Model:**
   Before making predictions, generate `ticket_model.pkl` (if not pre-supplied):
   ```bash
   python -m app.core.train_model
   ```
   *Alternatively, start the server and call the `/train` endpoint.*

4. **Start the FastAPI Server:**
   ```bash
   uvicorn app.main:app --reload
   ```

5. **API Documentation:**
   Once running, visit `http://127.0.0.1:8000/docs` for the interactive Swagger UI.
