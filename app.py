import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from api.embedding_controller import router
from services.embedding_service import embedding_service

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: load model on startup."""
    logger.info("IndexForge Embedding Service starting up...")
    embedding_service.load_model()
    logger.info("Embedding Service is ready to accept requests.")
    yield
    logger.info("IndexForge Embedding Service shutting down...")


app = FastAPI(
    title="IndexForge Embedding Service",
    description="Embedding generation microservice for IndexForge",
    version="1.0.0",
    lifespan=lifespan
)

# Register routes
app.include_router(router)


# Global exception handler for validation errors
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle validation errors with structured response."""
    errors = exc.errors()
    messages = []
    for error in errors:
        field = " -> ".join(str(loc) for loc in error["loc"])
        messages.append(f"{field}: {error['msg']}")
    error_message = "; ".join(messages)
    logger.warning(f"Validation error: {error_message}")
    return JSONResponse(
        status_code=400,
        content={"error": error_message}
    )


# Global exception handler for unhandled exceptions
@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle all unhandled exceptions with structured response."""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"error": f"Internal server error: {str(exc)}"}
    )