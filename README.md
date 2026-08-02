# IndexForge Embedding Service

A standalone Python microservice that exposes an HTTP API for generating text embeddings using `all-MiniLM-L6-v2`.

## Architecture

```
Spring Boot Search Service
        ↓ HTTP
Embedding Service (Python)
        ↓
all-MiniLM-L6-v2
```

## Tech Stack

- **FastAPI** - Web framework
- **uvicorn** - ASGI server
- **sentence-transformers** - Embedding model
- **pydantic** - Data validation

## Project Structure

```
embedding-service/
│
├── app.py
├── requirements.txt
├── Dockerfile
├── README.md
│
├── models/
│   ├── request_models.py
│   └── response_models.py
│
├── services/
│   └── embedding_service.py
│
└── api/
    └── embedding_controller.py
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
uvicorn app:app --reload
```

The service will start on `http://localhost:8000`.

## API Endpoints

### Health Check

```bash
curl http://localhost:8000/health
```

Response:

```json
{
  "status": "UP",
  "model": "all-MiniLM-L6-v2"
}
```

### Generate Embedding

```bash
curl -X POST http://localhost:8000/api/v1/embed \
-H "Content-Type: application/json" \
-d '{"text":"large predators in asia"}'
```

Response:

```json
{
  "dimension": 384,
  "embedding": [0.0123, -0.0456, ...]
}
```

## Validation

The service rejects:

- `null` text
- Empty text
- Whitespace-only text

With HTTP 400 response:

```json
{
  "error": "body -> text: Value error, Text must not be null, empty, or whitespace-only"
}
```

## Docker

### Build

```bash
docker build -t indexforge-embedding-service .
```

### Run

```bash
docker run -p 8000:8000 indexforge-embedding-service
```

## Test

```bash
# Health check
curl http://localhost:8000/health

# Generate embedding
curl -X POST http://localhost:8000/api/v1/embed \
-H "Content-Type: application/json" \
-d '{"text":"large predators in asia"}'

# Test validation (empty text)
curl -X POST http://localhost:8000/api/v1/embed \
-H "Content-Type: application/json" \
-d '{"text":"   "}'
```
