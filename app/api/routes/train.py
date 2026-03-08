from fastapi import APIRouter, HTTPException
from app.core.train_model import train_and_save_model
from app.models.schemas import TrainResponse

router = APIRouter()

@router.post("/train", response_model=TrainResponse)
def train_endpoint():
    try:
        best_name, score, best_eval, all_evals = train_and_save_model()
        
        return {
            "message": "Training finished!",
            "best_model": best_name,
            "both_models_evaluation": all_evals
        }
    except Exception as e:
        # If training fails, show the error
        raise HTTPException(status_code=500, detail=str(e))
