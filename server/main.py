"""FastAPI TTS Server for Daimonic Radio.

Provides HTTP and WebSocket endpoints for text-to-speech generation.
Uses Qwen3-TTS with persistent model loading and request queuing.

Usage:
    # With real model
    uvicorn server.main:app --host 0.0.0.0 --port 8000

    # With mock mode (no model needed)
    TTS_MOCK=true uvicorn server.main:app --host 0.0.0.0 --port 8000

Environment Variables:
    TTS_MOCK: Set to "true" for mock mode (testing without model)
    TTS_BEARER_TOKEN: Optional bearer token for authentication
    TTS_MODEL: Model name (default: Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)
    TTS_FAST: Set to "true" for bfloat16 on MPS (M4+ recommended)
    TTS_TIMEOUT: Generation timeout in seconds (default: 60)
    TTS_WS_CHUNK_SIZE: WebSocket chunk size in bytes (default: 8192)

Audio Output Formats:
    - pcm: Raw Float32 little-endian (default, for direct playback)
    - wav: WAV format with headers (for debugging/testing)
    - aac: ADTS-wrapped AAC (for HLS streaming, RFC 8216 compliant)

Authentication:
    - HTTP endpoints: Bearer token in Authorization header
    - WebSocket: Token in JSON payload ({"token": "..."}) per-message
      This allows stateless auth and matches RemoteTTSClient expectations.
"""

import asyncio
import logging
import os
import secrets
import struct
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from typing import AsyncGenerator, Literal, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect, Depends, Header
from fastapi.responses import Response
from pydantic import BaseModel

from .audio_encoder import encode_to_aac, encode_to_wav, check_ffmpeg_available

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MOCK_MODE = os.getenv("TTS_MOCK", "").lower() == "true"
BEARER_TOKEN = os.getenv("TTS_BEARER_TOKEN")
MODEL_NAME = os.getenv("TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
FAST_MODE = os.getenv("TTS_FAST", "").lower() == "true"
GENERATION_TIMEOUT = float(os.getenv("TTS_TIMEOUT", "60"))
WS_CHUNK_SIZE = int(os.getenv("TTS_WS_CHUNK_SIZE", "8192"))


# ---------------------------------------------------------------------------
# Engine initialization
# ---------------------------------------------------------------------------

# Global engine instance (initialized in lifespan)
engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model at startup, cleanup at shutdown."""
    global engine

    if MOCK_MODE:
        from .mock_engine import MockTTSEngine
        engine = MockTTSEngine(model_name=MODEL_NAME)
    else:
        from .tts_engine import TTSEngine
        engine = TTSEngine(
            model_name=MODEL_NAME,
            fast_mode=FAST_MODE,
        )

    # Load model (blocking, but only at startup)
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, engine.load)

    # Start the queue worker
    worker_task = asyncio.create_task(queue_worker())

    yield

    # Cleanup: send shutdown sentinel and wait for worker to finish
    await job_queue.put(None)  # Shutdown sentinel
    try:
        await asyncio.wait_for(worker_task, timeout=5.0)
    except asyncio.TimeoutError:
        # Force cancel if worker doesn't finish in time
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="Qwen3-TTS Server",
    description="Text-to-speech API for Daimonic Radio",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

async def verify_token(authorization: Optional[str] = Header(None)):
    """Verify bearer token if configured.

    Uses constant-time comparison to prevent timing attacks.
    """
    if not BEARER_TOKEN:
        return True  # No auth required

    if not authorization:
        raise HTTPException(status_code=401, detail="Missing authorization header")

    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid authorization format")

    token = authorization[7:]
    # Use constant-time comparison to prevent timing attacks
    if not secrets.compare_digest(token.encode(), BEARER_TOKEN.encode()):
        raise HTTPException(status_code=401, detail="Invalid token")

    return True


# ---------------------------------------------------------------------------
# Request Queue
# ---------------------------------------------------------------------------

@dataclass
class TTSJob:
    """A TTS generation job in the queue."""
    id: str
    text: str
    speaker: str
    instruct: Optional[str]
    future: asyncio.Future


# FIFO queue for sequential processing (initialized in lifespan)
job_queue: asyncio.Queue[Optional[TTSJob]] = asyncio.Queue()

# Shutdown signal
_shutdown_event: Optional[asyncio.Event] = None


async def queue_worker():
    """Process TTS jobs sequentially from the queue."""
    loop = asyncio.get_event_loop()

    while True:
        job = await job_queue.get()

        # Check for shutdown sentinel
        if job is None:
            job_queue.task_done()
            break

        try:
            # Run generation in executor (blocking call)
            result = await loop.run_in_executor(
                None,
                lambda j=job: engine.generate(
                    text=j.text,
                    speaker=j.speaker,
                    instruct=j.instruct,
                )
            )
            # Only set result if future not already cancelled
            if not job.future.done():
                job.future.set_result(result)
        except Exception as e:
            # Only set exception if future not already done
            if not job.future.done():
                job.future.set_exception(e)
        finally:
            job_queue.task_done()


# ---------------------------------------------------------------------------
# Request/Response Models
# ---------------------------------------------------------------------------

class AudioFormat(str, Enum):
    """Supported audio output formats."""
    PCM = "pcm"  # Raw Float32 little-endian (default)
    WAV = "wav"  # WAV with headers
    AAC = "aac"  # ADTS-wrapped AAC (HLS compliant)


class TTSRequest(BaseModel):
    """TTS generation request."""
    text: str
    speaker: str = "Ryan"
    instruct: Optional[str] = None
    speed: float = 1.0  # Reserved for future use
    format: AudioFormat = AudioFormat.PCM  # Output format


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    queue_size: int
    mock_mode: bool = False
    ffmpeg_available: bool = False
    supported_formats: list[str] = ["pcm", "wav"]


class QueueStatusResponse(BaseModel):
    """Queue status response."""
    queue_size: int
    model_loaded: bool


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    status = engine.get_status() if engine else {}
    model_loaded = status.get("model_loaded", False)

    # Check ffmpeg availability (logs internally if failed)
    ffmpeg_ok = check_ffmpeg_available(log_on_failure=True)
    supported = ["pcm", "wav"]
    if ffmpeg_ok:
        supported.append("aac")

    # Log degraded states for monitoring
    if not model_loaded:
        logger.warning("Health check: model not loaded yet")
    if not ffmpeg_ok:
        logger.info("Health check: ffmpeg not available, AAC encoding disabled")

    return HealthResponse(
        status="healthy" if model_loaded else "loading",
        model_loaded=model_loaded,
        queue_size=job_queue.qsize(),
        mock_mode=status.get("mock_mode", False),
        ffmpeg_available=ffmpeg_ok,
        supported_formats=supported,
    )


@app.get("/queue/status", response_model=QueueStatusResponse)
async def queue_status():
    """Get current queue status."""
    return QueueStatusResponse(
        queue_size=job_queue.qsize(),
        model_loaded=engine.is_loaded() if engine else False,
    )


@app.post("/tts/generate", dependencies=[Depends(verify_token)])
async def generate_tts(request: TTSRequest):
    """Generate TTS audio.

    Supports multiple output formats via the 'format' field:
    - pcm: Raw Float32 little-endian (default, for direct playback)
    - wav: WAV format with headers (for debugging/testing)
    - aac: ADTS-wrapped AAC (for HLS streaming, RFC 8216 compliant)

    Returns binary audio data with appropriate Content-Type header.
    """
    if not engine or not engine.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Check ffmpeg availability for AAC format
    if request.format == AudioFormat.AAC and not check_ffmpeg_available():
        raise HTTPException(
            status_code=503,
            detail="AAC encoding requires ffmpeg. Install with: brew install ffmpeg"
        )

    # Create job and add to queue
    job = TTSJob(
        id=str(uuid4()),
        text=request.text,
        speaker=request.speaker,
        instruct=request.instruct,
        future=asyncio.get_event_loop().create_future(),
    )
    await job_queue.put(job)

    # Wait for result
    try:
        result = await asyncio.wait_for(job.future, timeout=GENERATION_TIMEOUT)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail=f"Generation timeout ({GENERATION_TIMEOUT}s)")

    # Convert to bytes based on requested format
    audio_bytes = result.audio.astype("<f4").tobytes()  # Start with Float32

    if request.format == AudioFormat.AAC:
        try:
            audio_bytes = encode_to_aac(
                audio_bytes,
                sample_rate=result.sample_rate,
                channels=1,
                bitrate="48k",
                input_format="f32le",
            )
            media_type = "audio/aac"
        except RuntimeError as e:
            logger.error(f"AAC encoding failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    elif request.format == AudioFormat.WAV:
        audio_bytes = encode_to_wav(
            audio_bytes,
            sample_rate=result.sample_rate,
            channels=1,
            input_format="f32le",
        )
        media_type = "audio/wav"
    else:
        # Default: raw PCM (Float32 little-endian)
        media_type = "audio/raw"

    return Response(
        content=audio_bytes,
        media_type=media_type,
        headers={
            "X-Sample-Rate": str(result.sample_rate),
            "X-Duration": str(result.duration),
            "X-Generation-Time": str(result.generation_time),
            "X-RTF": str(result.rtf),
            "X-Format": request.format.value,
        },
    )


@app.websocket("/tts/stream")
async def tts_websocket(websocket: WebSocket):
    """WebSocket endpoint for streaming TTS.

    Protocol:
    1. Client connects (no auth required at connection time)
    2. Client sends JSON: {"text": "...", "speaker": "Ryan", "instruct": "...", "token": "..."}
       - Token is validated per-message if TTS_BEARER_TOKEN is configured
       - This allows stateless auth and matches RemoteTTSClient expectations
    3. Server sends binary chunks (Float32Array, chunk size configurable via TTS_WS_CHUNK_SIZE)
    4. Server sends JSON: {"status": "done", "duration": ..., "sample_rate": ...}

    Note: Audio is generated fully before chunked delivery (not true streaming).
    True streaming would require model support for incremental output.
    Chunking provides smoother client-side buffering for large audio responses.
    """
    await websocket.accept()

    try:
        while True:
            # Receive request
            data = await websocket.receive_json()

            # Verify token if configured (constant-time comparison)
            if BEARER_TOKEN:
                token = data.get("token", "")
                # Use constant-time comparison to prevent timing attacks
                if not secrets.compare_digest(token.encode(), BEARER_TOKEN.encode()):
                    await websocket.send_json({"status": "error", "message": "Authentication failed"})
                    continue

            text = data.get("text", "")
            speaker = data.get("speaker", "Ryan")
            instruct = data.get("instruct")

            if not text:
                await websocket.send_json({"status": "error", "message": "Missing text"})
                continue

            if not engine or not engine.is_loaded():
                await websocket.send_json({"status": "error", "message": "Service unavailable"})
                continue

            # Create job and add to queue
            job = TTSJob(
                id=str(uuid4()),
                text=text,
                speaker=speaker,
                instruct=instruct,
                future=asyncio.get_event_loop().create_future(),
            )
            await job_queue.put(job)

            # Wait for result
            try:
                result = await asyncio.wait_for(job.future, timeout=GENERATION_TIMEOUT)
            except asyncio.TimeoutError:
                await websocket.send_json({"status": "error", "message": "Generation timeout"})
                continue
            except Exception as e:
                # Log the actual error internally, send generic message to client
                logger.error(f"TTS generation failed in WebSocket: {e}")
                await websocket.send_json({"status": "error", "message": "Generation failed"})
                continue

            # Send audio as binary
            audio_bytes = result.audio.astype("<f4").tobytes()

            # Send in chunks for smoother client-side buffering
            for i in range(0, len(audio_bytes), WS_CHUNK_SIZE):
                chunk = audio_bytes[i:i + WS_CHUNK_SIZE]
                await websocket.send_bytes(chunk)

            # Send completion message
            await websocket.send_json({
                "status": "done",
                "duration": result.duration,
                "sample_rate": result.sample_rate,
                "generation_time": result.generation_time,
            })

    except WebSocketDisconnect:
        logger.debug("WebSocket client disconnected")
    except Exception as e:
        # Log the actual error internally
        logger.error(f"WebSocket error: {e}")
        try:
            # Send generic error to client (don't leak exception details)
            await websocket.send_json({"status": "error", "message": "Internal server error"})
        except Exception as send_error:
            # Connection may be closed, log and ignore
            logger.debug(f"Could not send error to WebSocket client: {send_error}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "server.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
