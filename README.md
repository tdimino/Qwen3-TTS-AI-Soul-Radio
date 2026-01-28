# Qwen3-TTS Local Installation

Open-source TTS from Alibaba's Qwen team with voice cloning, voice design, and 10-language support.

## System Prerequisites (Mac Mini M4)

For optimal performance on Apple Silicon:

```bash
# Required for audio processing
brew install portaudio ffmpeg sox
```

## Installation

```bash
cd /Users/tomdimino/Desktop/Programming/qwen3-tts
./install.sh
```

This will:
1. Create a `.venv` with uv
2. Install `qwen-tts` package + dependencies
3. Create CLI wrapper scripts

After installation, add to PATH:
```bash
echo 'export PATH="/Users/tomdimino/Desktop/Programming/qwen3-tts:$PATH"' >> ~/.zshrc
source ~/.zshrc
```

## Usage

### CLI Tools

```bash
# Web UI demo
qwen-tts demo

# Generate with preset voices
qwen-tts generate "Hello world" --speaker Ryan --lang English
qwen-tts generate "Hello world" --speaker Vivian --instruct "Very excited"

# Clone a voice (needs 3+ second reference audio)
qwen-tts clone "New text to speak" reference.wav

# Design a voice from description
qwen-tts design "Hello there" "Warm British female voice, mid-30s, friendly"
```

### FastAPI Server (for Daimonic Radio)

```bash
# Start the TTS server (loads model at startup)
qwen-tts serve --port 8000

# Mock mode for testing without loading model
qwen-tts serve --mock --port 8000

# Or directly with uvicorn
.venv/bin/uvicorn server.main:app --host 0.0.0.0 --port 8000

# Mock mode with uvicorn
TTS_MOCK=true .venv/bin/uvicorn server.main:app --host 0.0.0.0 --port 8000
```

**Environment Variables:**
| Variable | Default | Description |
|----------|---------|-------------|
| `TTS_MOCK` | `false` | Set to `true` for mock mode (testing without model) |
| `TTS_BEARER_TOKEN` | none | Optional bearer token for authentication |
| `TTS_MODEL` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | Model name |
| `TTS_FAST` | `false` | Set to `true` for bfloat16 on MPS (M4+ recommended) |
| `TTS_TIMEOUT` | `60` | Generation timeout in seconds |
| `TTS_WS_CHUNK_SIZE` | `8192` | WebSocket chunk size in bytes |

**Apple Silicon Optimizations (M4):**

The codebase is optimized for Apple Silicon with:
- `attn_implementation="sdpa"` - Scaled Dot-Product Attention (Mac-compatible, vs FlashAttention2)
- `torch.bfloat16` dtype when `TTS_FAST=true` (M4 native support, ~50% memory savings)
- MPS synchronization for accurate timing
- MPS memory cache cleanup on model unload

For best performance on Mac Mini M4, set `TTS_FAST=true`.

**Endpoints:**

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check with model status |
| POST | `/tts/generate` | Generate audio (returns raw Float32Array) |
| WS | `/tts/stream` | WebSocket for streaming chunks |

**Request format:**
```json
{
  "text": "Hello world",
  "speaker": "Ryan",
  "instruct": "Thoughtful, deliberate",
  "speed": 1.0
}
```

**Authentication:**
- HTTP: Bearer token in `Authorization` header
- WebSocket: Token in JSON payload (`{"token": "..."}`) per-message

This allows stateless WebSocket auth and matches RemoteTTSClient expectations.

## Daimonic Radio Integration

This TTS server powers the Daimonic Radio two-soul AI radio station.

| Soul | Speaker | Style |
|------|---------|-------|
| **Kothar** | Ryan | "Thoughtful, deliberate, ancient wisdom" |
| **Artifex** | Aiden | "Warm, curious, gently enthusiastic" |

The radio client (`minoanmystery-astro/src/lib/radio/tts/RemoteTTSClient.ts`) expects:
- Sample rate: 12000 Hz (12Hz model)
- Response: Raw binary Float32Array
- WebSocket: Binary chunks + JSON control messages

## Available Speakers (CustomVoice)

| Speaker | Language | Description |
|---------|----------|-------------|
| Ryan | English | Dynamic male, strong rhythm |
| Aiden | English | Sunny American male |
| Vivian | Chinese | Bright young female |
| Serena | Chinese | Warm gentle female |
| Uncle_Fu | Chinese | Seasoned low male |
| Dylan | Chinese (Beijing) | Clear natural male |
| Eric | Chinese (Sichuan) | Lively husky male |
| Ono_Anna | Japanese | Playful nimble female |
| Sohee | Korean | Warm emotional female |

## Models

| Model | Size | Use Case |
|-------|------|----------|
| 0.6B-CustomVoice | ~1.2GB | Preset voices, lightweight |
| 1.7B-CustomVoice | ~3.4GB | Preset voices + instruction control |
| 1.7B-VoiceDesign | ~3.4GB | Create voices from descriptions |
| 1.7B-Base | ~3.4GB | Voice cloning from 3s audio |

**Recommended for Daimonic Radio:** `1.7B-CustomVoice` (enables style instructions)

## Verification

Test the server is working:

```bash
# Terminal 1: Start server in mock mode
qwen-tts serve --mock --port 8000

# Terminal 2: Test health check
curl http://localhost:8000/health
# Expected: {"status":"healthy","model_loaded":true,"queue_size":0,"mock_mode":true}

# Terminal 2: Test audio generation
curl -X POST http://localhost:8000/tts/generate \
  -H "Content-Type: application/json" \
  -d '{"text": "The labyrinth awaits.", "speaker": "Ryan"}' \
  -o test.raw

# Check file size (should be >0)
ls -la test.raw
```

## Links

- [GitHub](https://github.com/QwenLM/Qwen3-TTS)
- [HuggingFace](https://huggingface.co/collections/Qwen/qwen3-tts)
- [Paper](https://arxiv.org/abs/2601.15621)
