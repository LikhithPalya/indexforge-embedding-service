import logging
import time
from sentence_transformers import SentenceTransformer
from typing import List

logger = logging.getLogger(__name__)

MODEL_NAME = "all-MiniLM-L6-v2"


class EmbeddingService:
    def __init__(self):
        self.model: SentenceTransformer | None = None
        self.model_name: str = MODEL_NAME

    def load_model(self) -> None:
        """Load the SentenceTransformer model once during startup."""
        logger.info(f"Loading model: {self.model_name}")
        start_time = time.time()
        self.model = SentenceTransformer(self.model_name)
        elapsed = time.time() - start_time
        logger.info(f"Model '{self.model_name}' loaded successfully in {elapsed:.2f}s")

    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for the given text."""
        if len(text) > 50:
            logger.info(f"Generating embedding for text: '{text[:50]}...'")
        else:
            logger.info(f"Generating embedding for text: '{text}'")
        start_time = time.time()
        embedding = self.model.encode(text)
        elapsed = time.time() - start_time
        logger.info(f"Embedding generated in {elapsed:.4f}s (dimension: {len(embedding)})")
        return embedding.tolist()

    def get_dimension(self) -> int:
        """Return the embedding dimension."""
        return self.model.get_sentence_embedding_dimension()


# Singleton instance
embedding_service = EmbeddingService()