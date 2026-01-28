#!/bin/bash
# Qwen3-TTS Installation Script (uv-based)
# Creates a virtual environment and installs qwen-tts for global use

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

echo "==================================="
echo "Qwen3-TTS Installation (uv)"
echo "==================================="

# Check for uv, install if missing
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "Using uv: $(uv --version)"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
uv venv "$VENV_DIR" --python 3.12

# Install packages
echo ""
echo "Installing qwen-tts and dependencies..."
uv pip install --python "$VENV_DIR/bin/python" qwen-tts soundfile

# Try to install flash-attn (optional)
echo ""
echo "Attempting to install flash-attn (optional, may fail on some systems)..."
if uv pip install --python "$VENV_DIR/bin/python" flash-attn --no-build-isolation 2>/dev/null; then
    echo "flash-attn installed successfully"
else
    echo "flash-attn not available (CPU-only or incompatible GPU) - continuing without it"
fi

# Create the wrapper script
echo ""
echo "Creating CLI wrapper..."
cat > "$SCRIPT_DIR/qwen-tts" << 'WRAPPER'
#!/bin/bash
# Qwen3-TTS CLI wrapper

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$SCRIPT_DIR/.venv/bin/python"

case "${1:-help}" in
    demo)
        shift
        MODEL="${1:-Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice}"
        PORT="${2:-8000}"
        "$SCRIPT_DIR/.venv/bin/qwen-tts-demo" "$MODEL" --port "$PORT"
        ;;
    generate)
        shift
        "$PYTHON" "$SCRIPT_DIR/generate.py" "$@"
        ;;
    clone)
        shift
        "$PYTHON" "$SCRIPT_DIR/clone.py" "$@"
        ;;
    design)
        shift
        "$PYTHON" "$SCRIPT_DIR/design.py" "$@"
        ;;
    python)
        shift
        "$PYTHON" "$@"
        ;;
    help|--help|-h)
        echo "Qwen3-TTS CLI"
        echo ""
        echo "Usage: qwen-tts <command> [args]"
        echo ""
        echo "Commands:"
        echo "  demo [model] [port]       Launch web UI (default: 1.7B-CustomVoice, port 8000)"
        echo "  generate <text> [opts]    Generate speech with preset voices"
        echo "  clone <text> <ref.wav>    Clone voice from reference audio"
        echo "  design <text> <desc>      Design voice from description"
        echo "  python <script.py>        Run Python in qwen-tts environment"
        echo ""
        echo "Examples:"
        echo "  qwen-tts demo"
        echo "  qwen-tts generate 'Hello world' --speaker Ryan"
        echo "  qwen-tts clone 'New text' reference.wav"
        echo "  qwen-tts design 'Hello' 'Warm British female voice'"
        ;;
    *)
        echo "Unknown command: $1 (run 'qwen-tts help')"
        exit 1
        ;;
esac
WRAPPER
chmod +x "$SCRIPT_DIR/qwen-tts"

# Create generate.py
cat > "$SCRIPT_DIR/generate.py" << 'GENPY'
#!/usr/bin/env python3
"""Generate speech with Qwen3-TTS CustomVoice model."""
import argparse
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

def main():
    parser = argparse.ArgumentParser(description="Generate speech with Qwen3-TTS")
    parser.add_argument("text", help="Text to synthesize")
    parser.add_argument("-o", "--output", default="output.wav", help="Output file")
    parser.add_argument("-s", "--speaker", default="Ryan",
                        choices=["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden", "Ono_Anna", "Sohee"])
    parser.add_argument("-l", "--lang", default="Auto", help="Language")
    parser.add_argument("-i", "--instruct", default="", help="Style instruction")
    parser.add_argument("--small", action="store_true", help="Use 0.6B model")
    args = parser.parse_args()

    model_name = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice" if args.small else "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print(f"Loading {model_name} on {device}...")
    model = Qwen3TTSModel.from_pretrained(model_name, device_map=device, dtype=dtype)

    print(f"Generating: '{args.text[:50]}...' with {args.speaker}")
    wavs, sr = model.generate_custom_voice(
        text=args.text, language=args.lang, speaker=args.speaker,
        instruct=args.instruct if args.instruct else None,
    )
    sf.write(args.output, wavs[0], sr)
    print(f"Saved: {args.output}")

if __name__ == "__main__":
    main()
GENPY

# Create clone.py
cat > "$SCRIPT_DIR/clone.py" << 'CLONEPY'
#!/usr/bin/env python3
"""Clone a voice with Qwen3-TTS Base model."""
import argparse
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

def main():
    parser = argparse.ArgumentParser(description="Clone voice with Qwen3-TTS")
    parser.add_argument("text", help="Text to synthesize")
    parser.add_argument("ref_audio", help="Reference audio file (3+ seconds)")
    parser.add_argument("-r", "--ref-text", default="", help="Transcript of reference")
    parser.add_argument("-o", "--output", default="cloned.wav", help="Output file")
    parser.add_argument("-l", "--lang", default="Auto", help="Language")
    parser.add_argument("--small", action="store_true", help="Use 0.6B model")
    args = parser.parse_args()

    model_name = "Qwen/Qwen3-TTS-12Hz-0.6B-Base" if args.small else "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print(f"Loading {model_name} on {device}...")
    model = Qwen3TTSModel.from_pretrained(model_name, device_map=device, dtype=dtype)

    print(f"Cloning from: {args.ref_audio}")
    wavs, sr = model.generate_voice_clone(
        text=args.text, language=args.lang, ref_audio=args.ref_audio,
        ref_text=args.ref_text if args.ref_text else None,
    )
    sf.write(args.output, wavs[0], sr)
    print(f"Saved: {args.output}")

if __name__ == "__main__":
    main()
CLONEPY

# Create design.py
cat > "$SCRIPT_DIR/design.py" << 'DESIGNPY'
#!/usr/bin/env python3
"""Design a voice with Qwen3-TTS VoiceDesign model."""
import argparse
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

def main():
    parser = argparse.ArgumentParser(description="Design voice with Qwen3-TTS")
    parser.add_argument("text", help="Text to synthesize")
    parser.add_argument("instruct", help="Voice description")
    parser.add_argument("-o", "--output", default="designed.wav", help="Output file")
    parser.add_argument("-l", "--lang", default="Auto", help="Language")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print(f"Loading VoiceDesign model on {device}...")
    model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map=device, dtype=dtype)

    print(f"Designing voice: '{args.instruct[:50]}...'")
    wavs, sr = model.generate_voice_design(text=args.text, language=args.lang, instruct=args.instruct)
    sf.write(args.output, wavs[0], sr)
    print(f"Saved: {args.output}")

if __name__ == "__main__":
    main()
DESIGNPY

echo ""
echo "==================================="
echo "Installation Complete!"
echo "==================================="
echo ""
echo "Add to PATH (run once):"
echo ""
echo "  echo 'export PATH=\"$SCRIPT_DIR:\$PATH\"' >> ~/.zshrc && source ~/.zshrc"
echo ""
echo "Usage:"
echo "  qwen-tts demo                         # Web UI on :8000"
echo "  qwen-tts generate 'Hello' -s Ryan     # Preset voice"
echo "  qwen-tts clone 'Text' ref.wav         # Voice clone"
echo "  qwen-tts design 'Text' 'Description'  # Voice design"
echo ""
