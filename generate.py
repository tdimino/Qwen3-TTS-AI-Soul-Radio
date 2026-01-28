#!/usr/bin/env python3
"""Generate speech with Qwen3-TTS CustomVoice model."""
import argparse
import time
import sys
import os

# Suppress flash-attn warning during import (CUDA-only, doesn't work on Apple Silicon)
_stderr = sys.stderr
_devnull_stderr = open(os.devnull, 'w')
try:
    sys.stderr = _devnull_stderr
    import torch
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel
finally:
    sys.stderr = _stderr
    _devnull_stderr.close()

def main():
    parser = argparse.ArgumentParser(description="Generate speech with Qwen3-TTS")
    parser.add_argument("text", help="Text to synthesize")
    parser.add_argument("-o", "--output", default="output.wav", help="Output file")
    parser.add_argument("-s", "--speaker", default="Ryan",
                        choices=["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden", "Ono_Anna", "Sohee"])
    parser.add_argument("-l", "--lang", default="Auto", help="Language")
    parser.add_argument("-i", "--instruct", default="", help="Style instruction")
    parser.add_argument("--small", action="store_true", help="Use 0.6B model")
    parser.add_argument("--fast", action="store_true", help="Use bfloat16 (saves memory, M4+ recommended)")
    args = parser.parse_args()

    model_name = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice" if args.small else "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"

    # Device selection: CUDA > MPS (Apple Silicon) > CPU
    if torch.cuda.is_available():
        device, dtype = "cuda:0", torch.bfloat16
    elif torch.backends.mps.is_available():
        device = "mps"
        # bfloat16 works on M4+ (PyTorch 2.10+), saves ~50% memory
        dtype = torch.bfloat16 if args.fast else torch.float32
    else:
        device, dtype = "cpu", torch.float32

    # Load model with timing (suppress flash-attn warning during load)
    print(f"Loading {model_name} on {device}...", file=sys.stderr)
    t_load_start = time.time()
    _stdout = sys.stdout
    _devnull_stdout = open(os.devnull, 'w')
    try:
        sys.stdout = _devnull_stdout
        model = Qwen3TTSModel.from_pretrained(
            model_name,
            device_map=device,
            dtype=dtype,
            attn_implementation="sdpa",  # Mac-compatible (vs flash_attention_2)
        )
    finally:
        sys.stdout = _stdout
        _devnull_stdout.close()
    t_load = time.time() - t_load_start
    print(f"Model loaded in {t_load:.1f}s", file=sys.stderr)

    # Generate with timing
    text_preview = args.text[:50] + "..." if len(args.text) > 50 else args.text
    print(f"Generating: '{text_preview}' with {args.speaker}", file=sys.stderr)
    t_gen_start = time.time()
    wavs, sr = model.generate_custom_voice(
        text=args.text, language=args.lang, speaker=args.speaker,
        instruct=args.instruct if args.instruct else None,
    )
    # Ensure GPU operations complete before timing (MPS/CUDA)
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()
    t_gen = time.time() - t_gen_start

    # Calculate stats
    audio_duration = len(wavs[0]) / sr
    rtf = t_gen / audio_duration  # Real-time factor

    sf.write(args.output, wavs[0], sr)
    print(f"Saved: {args.output}", file=sys.stderr)
    print(f"Stats: {t_gen:.1f}s to generate {audio_duration:.1f}s audio (RTF: {rtf:.2f}x)", file=sys.stderr)

if __name__ == "__main__":
    main()
