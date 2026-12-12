from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from backend.app.rag.answer_generator import generate_answer


# Create FastAPI application
app = FastAPI(
    title="IntelliResearch API",
    description="AI-powered research assistant using RAG",
    version="1.0.0"
)


# Define input format
class QuestionRequest(BaseModel):
    question: str


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to IntelliResearch API",
        "status": "Running"
    }


# Ask question endpoint
@app.post("/ask")
def ask_question(request: QuestionRequest):

    try:
        answer = generate_answer(request.question)

        return {
            "question": request.question,
            "answer": answer
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )