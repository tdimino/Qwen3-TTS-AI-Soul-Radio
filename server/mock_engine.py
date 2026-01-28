"""Mock TTS engine for testing without the model.

Generates sine wave audio that mimics real TTS timing.
Enable with TTS_MOCK=true environment variable.
"""

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class TTSResult:
    """Result from TTS generation (same interface as real engine)."""
    audio: np.ndarray
    sample_rate: int
    duration: float
    generation_time: float
    rtf: float


class MockTTSEngine:
    """Mock TTS engine that generates test audio.

    Produces a sine wave tone with duration proportional to text length.
    Simulates realistic generation timing (~1:1 RTF).
    """

    SAMPLE_RATE = 12000

    # Approximate words per second for speech
    WORDS_PER_SECOND = 2.5

    # Different frequencies for different speakers (for testing)
    SPEAKER_FREQUENCIES = {
        "Ryan": 220,      # A3 - lower male voice
        "Aiden": 262,     # C4 - higher male voice
        "Vivian": 330,    # E4 - female voice
        "Serena": 349,    # F4 - female voice
        "default": 256,
    }

    def __init__(self, model_name: str = "mock", **kwargs):
        """Initialize mock engine. Accepts same args as real engine for compatibility."""
        self.model_name = model_name
        self._loaded = False
        self._load_time: Optional[float] = None

    def load(self) -> float:
        """Simulate model loading (instant)."""
        print("[MockTTSEngine] Mock mode enabled - no model loaded")
        self._load_time = 0.01
        self._loaded = True
        return self._load_time

    def is_loaded(self) -> bool:
        """Check if 'loaded' (always true after load())."""
        return self._loaded

    def generate(
        self,
        text: str,
        speaker: str = "Ryan",
        instruct: Optional[str] = None,
        language: str = "Auto",
    ) -> TTSResult:
        """Generate mock audio (sine wave).

        Duration based on text length, simulates ~1:1 RTF.
        """
        if not self._loaded:
            raise RuntimeError("Mock engine not loaded. Call load() first.")

        # Estimate duration from text length
        word_count = len(text.split())
        duration = max(0.5, word_count / self.WORDS_PER_SECOND)

        # Simulate generation time (~1:1 RTF with small variance)
        simulated_rtf = 0.8 + np.random.random() * 0.4  # 0.8-1.2 RTF
        generation_time = duration * simulated_rtf

        # Actually wait a bit to simulate processing (capped at 0.5s)
        time.sleep(min(0.5, generation_time * 0.1))

        # Generate sine wave
        freq = self.SPEAKER_FREQUENCIES.get(speaker, self.SPEAKER_FREQUENCIES["default"])
        t = np.linspace(0, duration, int(self.SAMPLE_RATE * duration), dtype=np.float32)

        # Add some variation based on instruct (just changes amplitude envelope)
        audio = np.sin(2 * np.pi * freq * t)

        # Apply envelope (fade in/out)
        fade_samples = int(0.05 * self.SAMPLE_RATE)  # 50ms fade
        if len(audio) > fade_samples * 2:
            audio[:fade_samples] *= np.linspace(0, 1, fade_samples)
            audio[-fade_samples:] *= np.linspace(1, 0, fade_samples)

        # Normalize to reasonable level
        audio = audio.astype(np.float32) * 0.5

        return TTSResult(
            audio=audio,
            sample_rate=self.SAMPLE_RATE,
            duration=duration,
            generation_time=generation_time,
            rtf=simulated_rtf,
        )

    def get_status(self) -> dict:
        """Get mock engine status."""
        return {
            "model_loaded": self._loaded,
            "model_name": "mock",
            "device": "cpu",
            "dtype": "float32",
            "load_time": self._load_time,
            "sample_rate": self.SAMPLE_RATE,
            "mock_mode": True,
        }
