"""Persistent TTS model wrapper for server mode.

Loads the model once at startup and reuses for all requests.
Based on generate.py patterns but optimized for server use.
"""

import sys
import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class TTSResult:
    """Result from TTS generation."""
    audio: np.ndarray  # Float32 audio samples
    sample_rate: int   # Always 12000 for 12Hz model
    duration: float    # Audio duration in seconds
    generation_time: float  # Time to generate in seconds
    rtf: float         # Real-time factor (gen_time / duration)


class TTSEngine:
    """Persistent Qwen3-TTS model wrapper.

    Loads the model once and provides a simple generate() interface.
    Thread-safe for use with asyncio (generation is synchronous but
    wrapped in executor by FastAPI).
    """

    SAMPLE_RATE = 12000  # Fixed for 12Hz model

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device: Optional[str] = None,
        fast_mode: bool = False,
    ):
        """Initialize the TTS engine.

        Args:
            model_name: HuggingFace model identifier
            device: Force device (cuda, mps, cpu) or auto-detect
            fast_mode: Use bfloat16 on MPS (M4+ recommended)
        """
        self.model_name = model_name
        self.fast_mode = fast_mode
        self.model = None
        self.device = device
        self.dtype = None
        self._load_time: Optional[float] = None

    def load(self) -> float:
        """Load the model. Returns load time in seconds."""
        import torch

        # Suppress flash-attn warning during import (with proper cleanup)
        _stderr = sys.stderr
        devnull_stderr = open(os.devnull, 'w')
        try:
            sys.stderr = devnull_stderr
            from qwen_tts import Qwen3TTSModel
        finally:
            sys.stderr = _stderr
            devnull_stderr.close()

        # Device selection: CUDA > MPS > CPU
        if self.device is None:
            if torch.cuda.is_available():
                self.device = "cuda:0"
                self.dtype = torch.bfloat16
            elif torch.backends.mps.is_available():
                self.device = "mps"
                self.dtype = torch.bfloat16 if self.fast_mode else torch.float32
            else:
                self.device = "cpu"
                self.dtype = torch.float32
        else:
            # Manual device, infer dtype (case-insensitive)
            device_lower = self.device.lower()
            if device_lower.startswith("cuda"):
                self.dtype = torch.bfloat16
            elif device_lower == "mps":
                self.dtype = torch.bfloat16 if self.fast_mode else torch.float32
            else:
                self.dtype = torch.float32

        print(f"[TTSEngine] Loading {self.model_name} on {self.device}...")
        t_start = time.time()

        # Suppress stdout during model load (with proper cleanup)
        _stdout = sys.stdout
        devnull_stdout = open(os.devnull, 'w')
        try:
            sys.stdout = devnull_stdout
            self.model = Qwen3TTSModel.from_pretrained(
                self.model_name,
                device_map=self.device,
                dtype=self.dtype,
                attn_implementation="sdpa",  # Mac-compatible (vs flash_attention_2)
            )
        finally:
            sys.stdout = _stdout
            devnull_stdout.close()

        self._load_time = time.time() - t_start
        print(f"[TTSEngine] Model loaded in {self._load_time:.1f}s")
        return self._load_time

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None

    def generate(
        self,
        text: str,
        speaker: str = "Ryan",
        instruct: Optional[str] = None,
        language: str = "Auto",
    ) -> TTSResult:
        """Generate speech from text.

        Args:
            text: Text to synthesize
            speaker: Voice preset (Ryan, Aiden, Vivian, etc.)
            instruct: Style instruction (e.g., "Thoughtful, deliberate")
            language: Language code or "Auto"

        Returns:
            TTSResult with audio data and metadata
        """
        if not self.is_loaded():
            raise RuntimeError("Model not loaded. Call load() first.")

        t_start = time.time()

        wavs, sr = self.model.generate_custom_voice(
            text=text,
            language=language,
            speaker=speaker,
            instruct=instruct if instruct else None,
        )

        # Ensure GPU operations complete before timing (MPS/CUDA)
        import torch
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()

        # Validate sample rate matches expected
        if sr != self.SAMPLE_RATE:
            raise RuntimeError(
                f"Model returned unexpected sample rate {sr}, expected {self.SAMPLE_RATE}"
            )

        generation_time = time.time() - t_start
        audio = wavs[0]  # First (and only) batch item
        duration = len(audio) / sr
        rtf = generation_time / duration if duration > 0 else 0

        return TTSResult(
            audio=audio,
            sample_rate=sr,
            duration=duration,
            generation_time=generation_time,
            rtf=rtf,
        )

    def unload(self):
        """Unload model and free memory."""
        if self.model is not None:
            import torch
            del self.model
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()

    def get_status(self) -> dict:
        """Get engine status for health checks."""
        return {
            "model_loaded": self.is_loaded(),
            "model_name": self.model_name,
            "device": self.device,
            "dtype": str(self.dtype) if self.dtype else None,
            "load_time": self._load_time,
            "sample_rate": self.SAMPLE_RATE,
        }
