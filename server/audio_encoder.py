"""
Audio Encoder - ffmpeg subprocess wrapper for AAC encoding.

Converts raw PCM audio to AAC (ADTS) format for HLS streaming.
Uses ffmpeg subprocess pipe for efficient streaming encoding.

Performance: ~10-50ms for 5s of audio on M1/M2 Mac Mini.

Security:
- Bitrate validated against allowlist to prevent command injection
- Sample rate and channels validated against safe ranges
- All subprocess calls use list form (not shell=True)
"""

import subprocess
import struct
from typing import Literal, Optional, Tuple
import logging

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Validation Constants
# ---------------------------------------------------------------------------

# Allowed bitrates for AAC encoding (prevents command injection)
ALLOWED_BITRATES = frozenset({
    "24k", "32k", "48k", "64k", "96k", "128k", "192k", "256k"
})

# Valid sample rate range (Hz)
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 48000

# Valid channel count range
MIN_CHANNELS = 1
MAX_CHANNELS = 2


def encode_to_aac(
    pcm_data: bytes,
    sample_rate: int = 12000,
    channels: int = 1,
    bitrate: str = "48k",
    input_format: Literal["f32le", "s16le"] = "f32le",
) -> bytes:
    """
    Convert raw PCM to AAC using ffmpeg subprocess pipe.

    Args:
        pcm_data: Raw PCM audio bytes
        sample_rate: Sample rate in Hz (default 12000 for Qwen TTS)
        channels: Number of audio channels (default 1 = mono)
        bitrate: AAC bitrate (default "48k" - optimal for 12kHz speech)
        input_format: PCM format - "f32le" for Float32, "s16le" for Int16

    Returns:
        ADTS-wrapped AAC audio bytes

    Raises:
        RuntimeError: If ffmpeg fails or is not installed
        ValueError: If inputs are invalid or pcm_data is empty
    """
    # Validate pcm_data
    if not pcm_data or len(pcm_data) == 0:
        raise ValueError("pcm_data cannot be empty")

    # Validate bitrate against allowlist (prevents command injection)
    if bitrate not in ALLOWED_BITRATES:
        raise ValueError(
            f"Invalid bitrate '{bitrate}'. Allowed: {sorted(ALLOWED_BITRATES)}"
        )

    # Validate sample_rate
    if not isinstance(sample_rate, int) or not (MIN_SAMPLE_RATE <= sample_rate <= MAX_SAMPLE_RATE):
        raise ValueError(
            f"Invalid sample_rate {sample_rate}. Must be integer between {MIN_SAMPLE_RATE}-{MAX_SAMPLE_RATE} Hz"
        )

    # Validate channels
    if not isinstance(channels, int) or not (MIN_CHANNELS <= channels <= MAX_CHANNELS):
        raise ValueError(
            f"Invalid channels {channels}. Must be integer between {MIN_CHANNELS}-{MAX_CHANNELS}"
        )

    # Validate input_format
    if input_format not in ("f32le", "s16le"):
        raise ValueError(f"Invalid input_format '{input_format}'. Must be 'f32le' or 's16le'")

    cmd = [
        "ffmpeg",
        "-y",  # Overwrite output
        "-f", input_format,  # Input format (Float32 or Int16 little-endian)
        "-ar", str(sample_rate),  # Sample rate
        "-ac", str(channels),  # Channels (mono)
        "-i", "pipe:0",  # Read from stdin
        "-c:a", "aac",  # AAC codec (native ffmpeg)
        "-b:a", bitrate,  # Bitrate
        "-f", "adts",  # ADTS container (HLS compatible, self-contained)
        "pipe:1",  # Output to stdout
    ]

    try:
        proc = subprocess.run(
            cmd,
            input=pcm_data,
            capture_output=True,
            check=True,
            timeout=30,  # 30s timeout for safety
        )
        return proc.stdout
    except subprocess.CalledProcessError as e:
        error_msg = e.stderr.decode() if e.stderr else "Unknown error"
        logger.error(f"ffmpeg encoding failed: {error_msg}")
        raise RuntimeError(f"AAC encoding failed: {error_msg}")
    except FileNotFoundError:
        logger.error("ffmpeg not found - please install ffmpeg")
        raise RuntimeError("ffmpeg not installed. Install with: brew install ffmpeg")
    except subprocess.TimeoutExpired:
        logger.error("ffmpeg encoding timed out")
        raise RuntimeError("AAC encoding timed out after 30 seconds")


def encode_to_wav(
    pcm_data: bytes,
    sample_rate: int = 12000,
    channels: int = 1,
    bits_per_sample: int = 16,
    input_format: Literal["f32le", "s16le"] = "f32le",
) -> bytes:
    """
    Convert raw PCM to WAV format.

    For Float32 input, converts to 16-bit PCM for WAV.

    Args:
        pcm_data: Raw PCM audio bytes
        sample_rate: Sample rate in Hz
        channels: Number of audio channels
        bits_per_sample: Output bits per sample (16 for WAV)
        input_format: Input PCM format

    Returns:
        WAV audio bytes with proper header

    Raises:
        ValueError: If inputs are invalid or pcm_data is empty
        RuntimeError: If encoding fails
    """
    # Validate inputs
    if not pcm_data or len(pcm_data) == 0:
        raise ValueError("pcm_data cannot be empty")

    if not isinstance(sample_rate, int) or not (MIN_SAMPLE_RATE <= sample_rate <= MAX_SAMPLE_RATE):
        raise ValueError(
            f"Invalid sample_rate {sample_rate}. Must be integer between {MIN_SAMPLE_RATE}-{MAX_SAMPLE_RATE} Hz"
        )

    if not isinstance(channels, int) or not (MIN_CHANNELS <= channels <= MAX_CHANNELS):
        raise ValueError(
            f"Invalid channels {channels}. Must be integer between {MIN_CHANNELS}-{MAX_CHANNELS}"
        )

    if bits_per_sample not in (8, 16, 24, 32):
        raise ValueError(f"Invalid bits_per_sample {bits_per_sample}. Must be 8, 16, 24, or 32")

    if input_format not in ("f32le", "s16le"):
        raise ValueError(f"Invalid input_format '{input_format}'. Must be 'f32le' or 's16le'")

    try:
        # Convert Float32 to Int16 if needed
        if input_format == "f32le":
            # Interpret as Float32
            float_samples = np.frombuffer(pcm_data, dtype="<f4")
            # Clamp and convert to Int16
            clamped = np.clip(float_samples, -1.0, 1.0)
            int16_samples = (clamped * 32767).astype("<i2")
            pcm_data = int16_samples.tobytes()

        data_size = len(pcm_data)
        byte_rate = sample_rate * channels * (bits_per_sample // 8)
        block_align = channels * (bits_per_sample // 8)

        # WAV header (44 bytes)
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + data_size,  # File size - 8
            b"WAVE",
            b"fmt ",
            16,  # fmt chunk size
            1,  # PCM format
            channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
            b"data",
            data_size,
        )

        return header + pcm_data

    except Exception as e:
        logger.error(f"WAV encoding failed: {e}")
        raise RuntimeError(f"WAV encoding failed: {e}")


def check_ffmpeg_available(log_on_failure: bool = True) -> bool:
    """
    Check if ffmpeg is installed and accessible.

    Args:
        log_on_failure: If True, logs the reason for failure

    Returns:
        True if ffmpeg is available, False otherwise
    """
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            timeout=5,
        )
        if result.returncode != 0:
            if log_on_failure:
                stderr = result.stderr.decode() if result.stderr else "Unknown error"
                logger.warning(f"ffmpeg check failed (returncode={result.returncode}): {stderr}")
            return False
        return True
    except FileNotFoundError:
        if log_on_failure:
            logger.warning("ffmpeg not found in PATH. Install with: brew install ffmpeg")
        return False
    except subprocess.TimeoutExpired:
        if log_on_failure:
            logger.warning("ffmpeg version check timed out after 5 seconds")
        return False
    except Exception as e:
        if log_on_failure:
            logger.warning(f"ffmpeg check failed with unexpected error: {e}")
        return False


def get_ffmpeg_status() -> Tuple[bool, Optional[str]]:
    """
    Check ffmpeg availability and return status with reason.

    Returns:
        Tuple of (available: bool, reason: Optional[str])
        - (True, None) if ffmpeg is available
        - (False, "reason") if ffmpeg is not available
    """
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            timeout=5,
        )
        if result.returncode != 0:
            stderr = result.stderr.decode() if result.stderr else "Unknown error"
            return False, f"ffmpeg returned error: {stderr}"
        return True, None
    except FileNotFoundError:
        return False, "ffmpeg not found in PATH"
    except subprocess.TimeoutExpired:
        return False, "ffmpeg version check timed out"
    except Exception as e:
        return False, f"Unexpected error: {e}"
