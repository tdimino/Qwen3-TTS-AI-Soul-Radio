# Qwen3-TTS Local Installation

## Principles

- **Always use `uv` over conda** for Python environment management
- uv is faster, simpler, and doesn't require conda activation

## Installation

Uses `uv` to create a `.venv` in this directory:
```bash
./install.sh
```

## Usage

```bash
qwen-tts demo                            # Web UI on :8000
qwen-tts generate "Hello" -s Ryan        # Preset voice
qwen-tts clone "Text" reference.wav      # Voice cloning
qwen-tts design "Text" "Voice desc"      # Voice design
qwen-tts serve --port 8000               # FastAPI server
```

## Available Speakers

Ryan, Aiden (English), Vivian, Serena, Uncle_Fu, Dylan, Eric (Chinese), Ono_Anna (Japanese), Sohee (Korean)

## Models

- `0.6B-CustomVoice` - Lightweight, preset voices
- `1.7B-CustomVoice` - Preset voices + instruction control (recommended for server)
- `1.7B-VoiceDesign` - Create voices from descriptions
- `1.7B-Base` - Voice cloning from 3s audio

## FastAPI Server Development

This repo contains the TTS server for Daimonic Radio.

### API Contract (expected by minoanmystery-astro)

**Endpoints:**
| Method | Path | Response |
|--------|------|----------|
| GET | `/health` | `{ status: 'healthy', model_loaded: bool, queue_size: int }` |
| POST | `/tts/generate` | Raw binary (Float32Array at 12000 Hz) |
| WS | `/tts/stream` | Binary chunks + `{ status: 'done' }` JSON |

**Request format:**
```json
{
  "text": "Hello world",
  "speaker": "Ryan",
  "instruct": "Thoughtful, deliberate",
  "speed": 1.0
}
```

**Authentication:** Bearer token in header (HTTP) or payload (WebSocket)

### Voice Mappings

| Soul | Speaker | Style Instruction |
|------|---------|-------------------|
| Kothar | Ryan | "Thoughtful, deliberate, ancient wisdom" |
| Artifex | Aiden | "Warm, curious, gently enthusiastic" |

### Key Files

| File | Purpose |
|------|---------|
| `generate.py` | CLI generation with preset voices |
| `clone.py` | Voice cloning from reference audio |
| `design.py` | Voice design from description |
| `server/main.py` | FastAPI server (to be created) |
| `server/tts_engine.py` | Persistent model wrapper |
| `server/mock_engine.py` | Mock mode for testing without model |

### Development Notes

- Model loads once at startup (not per-request like CLI tools)
- MPS (Apple Silicon) is default device
- Use `--fast` flag for bfloat16 on M4+ chips
- Sample rate is 12000 Hz (12Hz model naming)
- RTF (real-time factor) is ~1:1, enabling prefetch-while-play

## Links

- [GitHub](https://github.com/QwenLM/Qwen3-TTS)
- [HuggingFace](https://huggingface.co/collections/Qwen/qwen3-tts)
- [Radio Client](../minoanmystery-astro/src/lib/radio/tts/RemoteTTSClient.ts)
