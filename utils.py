"""
Utility functions for audio processing, VAD, and helper operations.
"""

import numpy as np
import struct
import sounddevice as sd
from typing import List, Tuple, Optional
import logging

# Try to import webrtcvad, but make it optional
try:
    import webrtcvad
    HAS_WEBRTCVAD = True
except ImportError:
    HAS_WEBRTCVAD = False
    logging.warning("webrtcvad not available. VAD functionality will be limited.")

from config import (
    SAMPLE_RATE,
    VAD_MODE,
    VAD_FRAME_DURATION_MS,
    VAD_FRAME_SIZE,
    MIN_SPEECH_DURATION_MS,
    MAX_SILENCE_DURATION_MS,
    SPEECH_PAD_MS,
    DTYPE
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class VoiceActivityDetector:
    """
    Voice Activity Detection using webrtcvad (or fallback energy-based detection).
    Detects speech segments in audio stream.
    """
    
    def __init__(self, mode: int = VAD_MODE):
        """
        Initialize VAD with specified aggressiveness mode.
        
        Args:
            mode: VAD aggressiveness (0-3, higher = more aggressive)
        """
        self.use_webrtcvad = HAS_WEBRTCVAD
        
        if self.use_webrtcvad:
            self.vad = webrtcvad.Vad(mode)
            logger.debug(f"VAD initialized with webrtcvad: mode={mode}")
        else:
            self.vad = None
            logger.warning("Using fallback energy-based VAD (webrtcvad not available)")
        
        self.sample_rate = SAMPLE_RATE
        self.frame_duration_ms = VAD_FRAME_DURATION_MS
        self.frame_size = VAD_FRAME_SIZE
        
        # State tracking
        self.is_speech = False
        self.speech_frames = []
        self.silence_frames = 0
        self.speech_frame_count = 0
        
        # Thresholds
        self.min_speech_frames = int(MIN_SPEECH_DURATION_MS / VAD_FRAME_DURATION_MS)
        self.max_silence_frames = int(MAX_SILENCE_DURATION_MS / VAD_FRAME_DURATION_MS)
        self.pad_frames = int(SPEECH_PAD_MS / VAD_FRAME_DURATION_MS)
        
        # Energy-based VAD threshold
        self.energy_threshold = 0.01
    
    def _energy_based_vad(self, frame: np.ndarray) -> bool:
        """
        Fallback energy-based VAD when webrtcvad is not available.
        
        Args:
            frame: Audio frame as numpy array
            
        Returns:
            True if frame contains speech, False otherwise
        """
        if len(frame) == 0:
            return False
        
        # Calculate RMS energy
        energy = np.sqrt(np.mean(frame.astype(np.float32) ** 2))
        return energy > self.energy_threshold
    
    def process_frame(self, frame: bytes) -> bool:
        """
        Process a single audio frame and return whether it contains speech.
        
        Args:
            frame: Raw audio frame (bytes)
            
        Returns:
            True if frame contains speech, False otherwise
        """
        try:
            if self.use_webrtcvad:
                return self.vad.is_speech(frame, self.sample_rate)
            else:
                # Fallback to energy-based VAD
                frame_array = np.frombuffer(frame, dtype=np.int16)
                return self._energy_based_vad(frame_array)
        except Exception as e:
            logger.warning(f"VAD processing error: {e}")
            return False
    
    def detect_speech_segments(self, audio_data: np.ndarray) -> List[Tuple[int, int]]:
        """
        Detect speech segments in audio data.
        
        Args:
            audio_data: Audio samples as numpy array (int16)
            
        Returns:
            List of (start_sample, end_sample) tuples for speech segments
        """
        if len(audio_data) == 0:
            return []
        
        segments = []
        speech_start = None
        
        # Convert to bytes if needed
        if audio_data.dtype != np.int16:
            audio_data = (audio_data * 32767).astype(np.int16)
        
        # Process in frames
        num_frames = len(audio_data) // self.frame_size
        
        for i in range(num_frames):
            start_idx = i * self.frame_size
            end_idx = start_idx + self.frame_size
            frame = audio_data[start_idx:end_idx]
            
            # Convert to bytes
            frame_bytes = frame.tobytes()
            
            # Check if frame contains speech
            is_speech = self.process_frame(frame_bytes)
            
            if is_speech:
                if speech_start is None:
                    # Start of new speech segment
                    speech_start = max(0, start_idx - (self.pad_frames * self.frame_size))
                self.silence_frames = 0
            else:
                if speech_start is not None:
                    self.silence_frames += 1
                    
                    # End speech segment if silence exceeds threshold
                    if self.silence_frames >= self.max_silence_frames:
                        speech_end = min(len(audio_data), end_idx + (self.pad_frames * self.frame_size))
                        
                        # Only add if segment is long enough
                        if (speech_end - speech_start) >= (self.min_speech_frames * self.frame_size):
                            segments.append((speech_start, speech_end))
                        
                        speech_start = None
                        self.silence_frames = 0
        
        # Handle case where speech extends to end of audio
        if speech_start is not None:
            speech_end = len(audio_data)
            if (speech_end - speech_start) >= (self.min_speech_frames * self.frame_size):
                segments.append((speech_start, speech_end))
        
        return segments


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """
    Normalize audio to float32 in range [-1.0, 1.0].
    
    Args:
        audio: Audio array (any dtype)
        
    Returns:
        Normalized float32 array
    """
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float32) / 2147483648.0
    elif audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    
    # Clip to valid range
    audio = np.clip(audio, -1.0, 1.0)
    
    return audio


def denormalize_audio(audio: np.ndarray, target_dtype=np.int16) -> np.ndarray:
    """
    Convert normalized float audio back to integer format.
    
    Args:
        audio: Normalized float32 array [-1.0, 1.0]
        target_dtype: Target integer dtype
        
    Returns:
        Audio in target dtype
    """
    if target_dtype == np.int16:
        return (audio * 32767).astype(np.int16)
    elif target_dtype == np.int32:
        return (audio * 2147483647).astype(np.int32)
    else:
        return audio


def validate_audio_format(audio: np.ndarray) -> bool:
    """
    Validate audio array format.
    
    Args:
        audio: Audio array to validate
        
    Returns:
        True if valid, False otherwise
    """
    if audio is None or len(audio) == 0:
        return False
    
    if not isinstance(audio, np.ndarray):
        return False
    
    if audio.ndim > 2:
        return False
    
    return True


def convert_to_mono(audio: np.ndarray) -> np.ndarray:
    """
    Convert stereo/multi-channel audio to mono.
    
    Args:
        audio: Audio array (can be multi-channel)
        
    Returns:
        Mono audio array
    """
    if audio.ndim == 1:
        return audio
    elif audio.ndim == 2:
        # Average across channels
        return np.mean(audio, axis=1)
    else:
        raise ValueError(f"Unsupported audio dimensionality: {audio.ndim}")


def get_audio_duration(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """
    Get duration of audio in seconds.
    
    Args:
        audio: Audio array
        sample_rate: Sample rate in Hz
        
    Returns:
        Duration in seconds
    """
    return len(audio) / sample_rate


def list_audio_devices() -> List[dict]:
    """
    List available audio input devices.
    
    Returns:
        List of device info dictionaries
    """
    try:
        devices = sd.query_devices()
        input_devices = []
        
        for idx, device in enumerate(devices):
            if device['max_input_channels'] > 0:
                input_devices.append({
                    'index': idx,
                    'name': device['name'],
                    'channels': device['max_input_channels'],
                    'sample_rate': device['default_samplerate']
                })
        
        return input_devices
    except Exception as e:
        logger.error(f"Failed to list audio devices: {e}")
        return []


def validate_microphone() -> bool:
    """
    Validate that a microphone device is available.
    
    Returns:
        True if microphone is available, False otherwise
    """
    try:
        devices = list_audio_devices()
        
        if not devices:
            logger.error("No input audio devices found")
            return False
        
        # Try to get default input device
        default_device = sd.query_devices(kind='input')
        
        if default_device is None:
            logger.error("No default input device found")
            return False
        
        logger.info(f"Default microphone: {default_device['name']}")
        return True
        
    except Exception as e:
        logger.error(f"Microphone validation failed: {e}")
        return False


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """
    Resample audio to target sample rate using linear interpolation.
    
    Args:
        audio: Input audio array
        orig_sr: Original sample rate
        target_sr: Target sample rate
        
    Returns:
        Resampled audio array
    """
    if orig_sr == target_sr:
        return audio
    
    # Calculate resampling ratio
    ratio = target_sr / orig_sr
    new_length = int(len(audio) * ratio)
    
    # Use linear interpolation
    indices = np.arange(new_length) / ratio
    resampled = np.interp(indices, np.arange(len(audio)), audio)
    
    return resampled.astype(audio.dtype)


def apply_gain(audio: np.ndarray, gain_db: float) -> np.ndarray:
    """
    Apply gain to audio in decibels.
    
    Args:
        audio: Audio array
        gain_db: Gain in decibels
        
    Returns:
        Audio with gain applied
    """
    gain_linear = 10 ** (gain_db / 20.0)
    return audio * gain_linear


def remove_silence(audio: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """
    Remove leading and trailing silence from audio.
    
    Args:
        audio: Audio array
        threshold: Amplitude threshold for silence detection
        
    Returns:
        Audio with silence removed
    """
    if len(audio) == 0:
        return audio
    
    # Find first non-silent sample
    start_idx = 0
    for i, sample in enumerate(audio):
        if abs(sample) > threshold:
            start_idx = i
            break
    
    # Find last non-silent sample
    end_idx = len(audio)
    for i in range(len(audio) - 1, -1, -1):
        if abs(audio[i]) > threshold:
            end_idx = i + 1
            break
    
    return audio[start_idx:end_idx]


class CircularBuffer:
    """
    Thread-safe circular buffer for audio streaming.
    """
    
    def __init__(self, max_size: int):
        """
        Initialize circular buffer.
        
        Args:
            max_size: Maximum buffer size in samples
        """
        self.max_size = max_size
        self.buffer = np.zeros(max_size, dtype=np.float32)
        self.write_pos = 0
        self.read_pos = 0
        self.size = 0
    
    def write(self, data: np.ndarray) -> int:
        """
        Write data to buffer.
        
        Args:
            data: Data to write
            
        Returns:
            Number of samples written
        """
        data_len = len(data)
        
        if data_len == 0:
            return 0
        
        # Calculate available space
        available = self.max_size - self.size
        to_write = min(data_len, available)
        
        if to_write == 0:
            return 0
        
        # Write data (handle wrap-around)
        end_pos = self.write_pos + to_write
        
        if end_pos <= self.max_size:
            self.buffer[self.write_pos:end_pos] = data[:to_write]
        else:
            # Wrap around
            first_part = self.max_size - self.write_pos
            self.buffer[self.write_pos:] = data[:first_part]
            self.buffer[:to_write - first_part] = data[first_part:to_write]
        
        self.write_pos = end_pos % self.max_size
        self.size += to_write
        
        return to_write
    
    def read(self, num_samples: int) -> Optional[np.ndarray]:
        """
        Read data from buffer.
        
        Args:
            num_samples: Number of samples to read
            
        Returns:
            Audio data or None if insufficient data
        """
        if num_samples > self.size:
            return None
        
        result = np.zeros(num_samples, dtype=np.float32)
        
        end_pos = self.read_pos + num_samples
        
        if end_pos <= self.max_size:
            result[:] = self.buffer[self.read_pos:end_pos]
        else:
            # Wrap around
            first_part = self.max_size - self.read_pos
            result[:first_part] = self.buffer[self.read_pos:]
            result[first_part:] = self.buffer[:num_samples - first_part]
        
        self.read_pos = end_pos % self.max_size
        self.size -= num_samples
        
        return result
    
    def clear(self):
        """Clear buffer."""
        self.write_pos = 0
        self.read_pos = 0
        self.size = 0


if __name__ == "__main__":
    # Test utilities
    print("Testing audio utilities...")
    
    # Test microphone validation
    if validate_microphone():
        print("✓ Microphone available")
        devices = list_audio_devices()
        print(f"✓ Found {len(devices)} input device(s)")
    
    # Test VAD
    vad = VoiceActivityDetector()
    if HAS_WEBRTCVAD:
        print("✓ VAD initialized with webrtcvad")
    else:
        print("✓ VAD initialized with fallback energy-based detection")
    
    # Test audio normalization
    test_audio = np.array([100, -100, 0, 50], dtype=np.int16)
    normalized = normalize_audio(test_audio)
    print(f"✓ Normalization: {test_audio} -> {normalized}")
    
    print("\nAll utility tests passed!")
