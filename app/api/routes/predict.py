from fastapi import APIRouter, HTTPException
from app.services.ticket_service import predict_ticket
from app.models.schemas import TicketRequest, TicketResponse

router = APIRouter()

@router.post("/predict", response_model=TicketResponse)
def predict_endpoint(ticket: TicketRequest):
    try:
        ticket_data = ticket.dict()
        result = predict_ticket(ticket_data)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
