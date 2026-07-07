import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from inference import ADAPTER_PATH, BASE_MODEL, engine
from schemas import GenerateRequest, GenerateResponse, HealthResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model once at startup, not per-request - this is the detail that
    # separates a serving layer from a notebook wrapped in decorators.
    logger.info("Starting up: loading model...")
    engine.load()
    yield
    logger.info("Shutting down.")


app = FastAPI(title="Aligned Assistant API", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        model_id=BASE_MODEL,
        adapter_loaded=engine.adapter_loaded,
    )


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    start = time.time()
    try:
        tools = [t.model_dump(exclude_none=True) for t in request.tools]
        action, raw, input_tokens, output_tokens = engine.generate(
            query=request.query,
            tools=tools,
            max_new_tokens=request.max_new_tokens,
        )
    except Exception as e:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail=str(e))

    elapsed = time.time() - start
    logger.info(f"Action={action['type'] if action else 'INVALID'} in {elapsed:.2f}s")

    return GenerateResponse(
        action=action,
        raw=raw,
        model_id=f"{BASE_MODEL}+{ADAPTER_PATH}" if engine.adapter_loaded else BASE_MODEL,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
