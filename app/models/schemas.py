from pydantic import BaseModel

class TicketRequest(BaseModel):
    ticket_subject: str
    ticket_description: str
    product: str
    customer_tier: str
    priority: str

class TicketResponse(BaseModel):
    predicted_team: str
    confidence: float

class TrainResponse(BaseModel):
    message: str
    best_model: str
    both_models_evaluation: dict
