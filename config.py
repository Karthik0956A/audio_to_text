"""
Configuration module for real-time multi-speaker transcription system.
Contains all constants and parameters used throughout the application.
"""

import os
import torch

# =========================================================
# AUDIO CONFIGURATION
# =========================================================
SAMPLE_RATE = 16000  # Hz - Required by both Whisper and pyannote
CHANNELS = 1  # Mono audio
DTYPE = 'int16'  # Audio data type for sounddevice

# VAD Configuration (webrtcvad)
VAD_MODE = 3  # Aggressiveness: 0 (least) to 3 (most aggressive)
VAD_FRAME_DURATION_MS = 30  # Must be 10, 20, or 30 ms
VAD_FRAME_SIZE = int(SAMPLE_RATE * VAD_FRAME_DURATION_MS / 1000)  # Samples per frame

# Speech Detection Parameters
MIN_SPEECH_DURATION_MS = 500  # Minimum speech duration to process (ms)
MAX_SILENCE_DURATION_MS = 800  # Maximum silence before ending speech segment (ms)
SPEECH_PAD_MS = 300  # Padding around detected speech (ms)

# Buffer Configuration
BUFFER_DURATION_SEC = 0.5  # Audio buffer size in seconds
BLOCKSIZE = int(SAMPLE_RATE * BUFFER_DURATION_SEC)  # Samples per buffer block

# Processing Configuration
MIN_CHUNK_DURATION = 1.0  # Minimum audio chunk duration for processing (seconds)
MAX_CHUNK_DURATION = 30.0  # Maximum audio chunk duration (seconds)
PROCESSING_OVERLAP = 0.5  # Overlap between chunks (seconds)

# =========================================================
# MODEL CONFIGURATION
# =========================================================

# Device Detection
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"

# Whisper Configuration
WHISPER_MODEL_SIZE = "large-v3" if DEVICE == "cuda" else "base"
WHISPER_LANGUAGE = "en"
WHISPER_TEMPERATURE = 0.0  # Minimize hallucination
WHISPER_BEAM_SIZE = 1  # Faster, more deterministic
WHISPER_BEST_OF = 1
WHISPER_PATIENCE = 1.0
WHISPER_VAD_FILTER = True  # Use VAD filter in Whisper
WHISPER_NO_SPEECH_THRESHOLD = 0.6  # Threshold for detecting no speech

# Pyannote Configuration
PYANNOTE_MODEL = "pyannote/speaker-diarization-3.1"
HF_TOKEN = os.environ.get("HF_TOKEN", None)

# Diarization Parameters
MIN_SPEAKERS = 1
MAX_SPEAKERS = 10  # Reasonable upper limit for conversations

# =========================================================
# OUTPUT CONFIGURATION
# =========================================================
OUTPUT_FORMAT = "Person {speaker_id}: {text}"
ENABLE_TIMESTAMPS = False  # Don't print timestamps as per requirements
MIN_TRANSCRIPTION_LENGTH = 3  # Minimum characters to display transcription

# =========================================================
# SYSTEM CONFIGURATION
# =========================================================
QUEUE_MAX_SIZE = 100  # Maximum audio chunks in queue
PROCESSING_TIMEOUT = 5.0  # Timeout for queue operations (seconds)
SHUTDOWN_GRACE_PERIOD = 2.0  # Grace period for shutdown (seconds)

# Thread Configuration
NUM_WORKER_THREADS = 2  # Number of processing threads

# =========================================================
# ERROR HANDLING
# =========================================================
MAX_RETRIES = 3  # Maximum retries for transient failures
RETRY_DELAY = 0.5  # Delay between retries (seconds)

# Logging Configuration
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
VERBOSE = False  # Enable verbose logging

# =========================================================
# VALIDATION
# =========================================================
def validate_config():
    """
    Validate configuration parameters at startup.
    Raises ValueError if configuration is invalid.
    """
    errors = []
    
    if VAD_FRAME_DURATION_MS not in [10, 20, 30]:
        errors.append(f"VAD_FRAME_DURATION_MS must be 10, 20, or 30, got {VAD_FRAME_DURATION_MS}")
    
    if VAD_MODE not in [0, 1, 2, 3]:
        errors.append(f"VAD_MODE must be 0-3, got {VAD_MODE}")
    
    if SAMPLE_RATE != 16000:
        errors.append(f"SAMPLE_RATE must be 16000 for Whisper and pyannote, got {SAMPLE_RATE}")
    
    if CHANNELS != 1:
        errors.append(f"CHANNELS must be 1 (mono), got {CHANNELS}")
    
    if MIN_CHUNK_DURATION <= 0:
        errors.append(f"MIN_CHUNK_DURATION must be positive, got {MIN_CHUNK_DURATION}")
    
    if MAX_CHUNK_DURATION <= MIN_CHUNK_DURATION:
        errors.append(f"MAX_CHUNK_DURATION must be > MIN_CHUNK_DURATION")
    
    if HF_TOKEN is None:
        errors.append("HF_TOKEN environment variable not set. Required for pyannote.audio")
    
    if errors:
        raise ValueError("Configuration validation failed:\n  " + "\n  ".join(errors))
    
    return True


if __name__ == "__main__":
    # Test configuration validation
    try:
        validate_config()
        print("Configuration valid!")
        print(f"Device: {DEVICE}")
        print(f"Whisper model: {WHISPER_MODEL_SIZE}")
        print(f"Compute type: {COMPUTE_TYPE}")
    except ValueError as e:
        print(f"Configuration error: {e}")
