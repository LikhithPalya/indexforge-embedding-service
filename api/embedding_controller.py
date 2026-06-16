import logging
from fastapi import APIRouter, HTTPException
from models.request_models import EmbedRequest
from models.response_models import EmbedResponse, HealthResponse
from services.embedding_service import embedding_service

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="UP",
        model=embedding_service.model_name
    )


@router.post("/api/v1/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest):
    """Generate embedding for the given text."""
    logger.info("Received embedding request")
    try:
        embedding = embedding_service.generate_embedding(request.text)
        dimension = len(embedding)
        return EmbedResponse(
            dimension=dimension,
            embedding=embedding
        )
    except Exception as e:
        logger.error(f"Error generating embedding: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))