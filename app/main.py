from fastapi import FastAPI
from app.api.routes import predict, train

app = FastAPI(title="Ticket Routing AI")

app.include_router(predict.router)
app.include_router(train.router)

@app.get("/")
def home():
    return {"status": "Ticket Routing AI is running!"}
