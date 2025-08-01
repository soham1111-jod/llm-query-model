from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import logging
from src.parser import parse_query
from src.utils import fetch_document_text
from src.embedder import embed_and_store_chunks
from src.retriever import retrieve_relevant_chunks
from src.evaluator import evaluate_answer

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

class QueryRequest(BaseModel):
    documents: str
    questions: List[str]

@app.post("/api/v1/hackrx/run")
async def run_query(payload: QueryRequest, authorization: Optional[str] = Header(None)):
    try:
        logger.info(f"Received request: documents={payload.documents[:50]}..., questions={payload.questions}")
        
        if authorization and not authorization.startswith("Bearer "):
            logger.error(f"Invalid authorization header: {authorization}")
            raise HTTPException(status_code=401, detail="Invalid authorization header")
        
        logger.info("Fetching document text...")
        document_text = await fetch_document_text(payload.documents)
        logger.info(f"Document text length: {len(document_text)}")
        
        logger.info("Embedding and storing chunks...")
        chunks = await embed_and_store_chunks(document_text)
        logger.info(f"Created {len(chunks)} chunks")

        responses = []
        for i, question in enumerate(payload.questions):
            logger.info(f"Processing question {i+1}: {question}")
            parsed = await parse_query(question)
            logger.info(f"Parsed query: {parsed}")
            
            top_chunks = await retrieve_relevant_chunks(parsed, chunks)
            logger.info(f"Retrieved {len(top_chunks)} relevant chunks")
            
            answer = await evaluate_answer(question, top_chunks)
            logger.info(f"Generated answer: {str(answer)[:100]}...")
            responses.append(answer)

        return {
            "status": "success",
            "query_summary": "Processed questions from document successfully.",
            "results": [
                {"question": q, "answer": a} for q, a in zip(payload.questions, responses)
            ]
        }

    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")
