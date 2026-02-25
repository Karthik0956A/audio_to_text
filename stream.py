"""
Audio stream capture module.
Handles real-time microphone input using sounddevice.
"""

import numpy as np
import sounddevice as sd
import queue
import threading
import logging
from typing import Optional, Callable
import time

from config import (
    SAMPLE_RATE,
    CHANNELS,
    BLOCKSIZE,
    QUEUE_MAX_SIZE,
    DTYPE
)
from utils import normalize_audio, validate_audio_format, convert_to_mono

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AudioStream:
    """
    Real-time audio stream capture from microphone.
    Uses non-blocking callback-based approach with thread-safe queue.
    """
    
    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        blocksize: int = BLOCKSIZE,
        device: Optional[int] = None
    ):
        """
        Initialize audio stream.
        
        Args:
            sample_rate: Sampling rate in Hz
            channels: Number of audio channels (1 for mono)
            blocksize: Number of samples per block
            device: Device index (None for default)
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.blocksize = blocksize
        self.device = device
        
        # Audio queue for buffering captured audio
        self.audio_queue = queue.Queue(maxsize=QUEUE_MAX_SIZE)
        
        # Stream state
        self.stream = None
        self.is_running = False
        self.is_stopped = False
        
        # Statistics
        self.frames_captured = 0
        self.frames_dropped = 0
        self.start_time = None
        
        # Error handling
        self.last_error = None
        
        logger.info(f"AudioStream initialized: sr={sample_rate}, ch={channels}, bs={blocksize}")
    
    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status):
        """
        Callback function called by sounddevice for each audio block.
        Runs in separate thread managed by sounddevice.
        
        Args:
            indata: Input audio data
            frames: Number of frames
            time_info: Timing information
            status: Status flags
        """
        if status:
            logger.warning(f"Audio callback status: {status}")
        
        try:
            # Convert to mono if needed
            if indata.ndim > 1 and indata.shape[1] > 1:
                audio_data = convert_to_mono(indata)
            else:
                audio_data = indata.flatten()
            
            # Normalize to float32
            audio_data = normalize_audio(audio_data)
            
            # Validate audio
            if not validate_audio_format(audio_data):
                logger.warning("Invalid audio format in callback")
                return
            
            # Put in queue (non-blocking)
            try:
                self.audio_queue.put_nowait(audio_data.copy())
                self.frames_captured += 1
            except queue.Full:
                self.frames_dropped += 1
                if self.frames_dropped % 10 == 0:
                    logger.warning(f"Audio queue full, dropped {self.frames_dropped} frames")
        
        except Exception as e:
            logger.error(f"Error in audio callback: {e}")
            self.last_error = e
    
    def start(self) -> bool:
        """
        Start audio capture stream.
        
        Returns:
            True if started successfully, False otherwise
        """
        if self.is_running:
            logger.warning("Stream already running")
            return True
        
        try:
            # Try to create input stream with default settings first
            logger.info("Attempting to open audio stream...")
            
            # List available devices for debugging
            try:
                devices = sd.query_devices()
                logger.debug(f"Available devices: {devices}")
                default_input = sd.query_devices(kind='input')
                logger.info(f"Using input device: {default_input['name']}")
            except Exception as e:
                logger.warning(f"Could not query devices: {e}")
            
            # Create input stream
            self.stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                blocksize=self.blocksize,
                device=self.device,
                dtype='float32',
                callback=self._audio_callback,
                latency='low'  # Try low latency mode
            )
            
            # Start the stream
            self.stream.start()
            self.is_running = True
            self.is_stopped = False
            self.start_time = time.time()
            
            logger.info("Audio stream started successfully")
            return True
        
        except sd.PortAudioError as e:
            logger.error(f"PortAudio error starting stream: {e}")
            logger.error("Possible causes:")
            logger.error("  1. Microphone is in use by another application")
            logger.error("  2. No microphone permission (check Windows Privacy settings)")
            logger.error("  3. Microphone driver issue")
            logger.error("\nTroubleshooting:")
            logger.error("  - Close other apps using microphone (Teams, Zoom, Discord, etc.)")
            logger.error("  - Check: Settings > Privacy > Microphone > Allow apps to access microphone")
            logger.error("  - Try unplugging and replugging USB microphone")
            self.last_error = e
            return False
        
        except Exception as e:
            logger.error(f"Failed to start audio stream: {e}")
            self.last_error = e
            return False
    
    def stop(self):
        """Stop audio capture stream."""
        if not self.is_running:
            return
        
        try:
            self.is_running = False
            
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
                self.stream = None
            
            # Clear queue
            while not self.audio_queue.empty():
                try:
                    self.audio_queue.get_nowait()
                except queue.Empty:
                    break
            
            self.is_stopped = True
            
            logger.info(f"Audio stream stopped. Captured {self.frames_captured} frames, dropped {self.frames_dropped}")
        
        except Exception as e:
            logger.error(f"Error stopping audio stream: {e}")
    
    def read(self, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        """
        Read audio chunk from queue.
        
        Args:
            timeout: Timeout in seconds (None for blocking)
            
        Returns:
            Audio data array or None if timeout/error
        """
        if not self.is_running and self.audio_queue.empty():
            return None
        
        try:
            audio_data = self.audio_queue.get(timeout=timeout)
            return audio_data
        except queue.Empty:
            return None
        except Exception as e:
            logger.error(f"Error reading from audio queue: {e}")
            return None
    
    def read_chunk(self, duration: float, timeout: float = 5.0) -> Optional[np.ndarray]:
        """
        Read audio chunk of specified duration.
        
        Args:
            duration: Duration in seconds
            timeout: Maximum time to wait for data
            
        Returns:
            Audio array of specified duration or None
        """
        required_samples = int(duration * self.sample_rate)
        chunks = []
        total_samples = 0
        
        start_time = time.time()
        
        while total_samples < required_samples:
            # Check timeout
            if time.time() - start_time > timeout:
                logger.warning(f"Timeout reading audio chunk (got {total_samples}/{required_samples} samples)")
                break
            
            # Read from queue
            audio_data = self.read(timeout=0.5)
            
            if audio_data is None:
                if not self.is_running:
                    break
                continue
            
            chunks.append(audio_data)
            total_samples += len(audio_data)
        
        if not chunks:
            return None
        
        # Concatenate all chunks
        audio = np.concatenate(chunks)
        
        # Trim to exact duration
        if len(audio) > required_samples:
            audio = audio[:required_samples]
        
        return audio
    
    def get_statistics(self) -> dict:
        """
        Get stream statistics.
        
        Returns:
            Dictionary with statistics
        """
        runtime = 0
        if self.start_time is not None:
            runtime = time.time() - self.start_time
        
        return {
            'is_running': self.is_running,
            'frames_captured': self.frames_captured,
            'frames_dropped': self.frames_dropped,
            'queue_size': self.audio_queue.qsize(),
            'runtime_seconds': runtime,
            'drop_rate': self.frames_dropped / max(1, self.frames_captured)
        }
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()
        return False


class AudioStreamBuffer:
    """
    Buffered audio stream that accumulates audio over time.
    Provides sliding window access to recent audio.
    """
    
    def __init__(
        self,
        stream: AudioStream,
        buffer_duration: float = 30.0,
        update_interval: float = 0.1
    ):
        """
        Initialize buffered audio stream.
        
        Args:
            stream: AudioStream instance
            buffer_duration: Buffer duration in seconds
            update_interval: Update interval in seconds
        """
        self.stream = stream
        self.buffer_duration = buffer_duration
        self.update_interval = update_interval
        
        # Initialize buffer
        max_samples = int(buffer_duration * stream.sample_rate)
        self.buffer = np.zeros(max_samples, dtype=np.float32)
        self.buffer_pos = 0
        self.buffer_full = False
        
        # Threading
        self.update_thread = None
        self.running = False
        self.lock = threading.Lock()
    
    def start(self):
        """Start buffer update thread."""
        if self.running:
            return
        
        self.running = True
        self.update_thread = threading.Thread(target=self._update_loop, daemon=True)
        self.update_thread.start()
        
        logger.info("AudioStreamBuffer started")
    
    def stop(self):
        """Stop buffer update thread."""
        self.running = False
        
        if self.update_thread is not None:
            self.update_thread.join(timeout=2.0)
        
        logger.info("AudioStreamBuffer stopped")
    
    def _update_loop(self):
        """Update loop that reads from stream and updates buffer."""
        while self.running:
            try:
                # Read audio from stream
                audio_data = self.stream.read(timeout=self.update_interval)
                
                if audio_data is None:
                    continue
                
                # Update buffer
                with self.lock:
                    self._append_to_buffer(audio_data)
            
            except Exception as e:
                logger.error(f"Error in buffer update loop: {e}")
                time.sleep(0.1)
    
    def _append_to_buffer(self, audio_data: np.ndarray):
        """
        Append audio data to circular buffer.
        
        Args:
            audio_data: Audio samples to append
        """
        data_len = len(audio_data)
        buffer_len = len(self.buffer)
        
        if data_len >= buffer_len:
            # Replace entire buffer
            self.buffer[:] = audio_data[-buffer_len:]
            self.buffer_pos = 0
            self.buffer_full = True
        else:
            # Append to buffer
            end_pos = self.buffer_pos + data_len
            
            if end_pos <= buffer_len:
                self.buffer[self.buffer_pos:end_pos] = audio_data
                self.buffer_pos = end_pos
            else:
                # Wrap around
                remaining = buffer_len - self.buffer_pos
                self.buffer[self.buffer_pos:] = audio_data[:remaining]
                self.buffer[:data_len - remaining] = audio_data[remaining:]
                self.buffer_pos = data_len - remaining
                self.buffer_full = True
    
    def get_audio(self, duration: Optional[float] = None) -> np.ndarray:
        """
        Get recent audio from buffer.
        
        Args:
            duration: Duration in seconds (None for entire buffer)
            
        Returns:
            Audio array
        """
        with self.lock:
            if duration is None:
                # Return entire buffer
                if self.buffer_full:
                    # Reorder circular buffer
                    return np.concatenate([
                        self.buffer[self.buffer_pos:],
                        self.buffer[:self.buffer_pos]
                    ])
                else:
                    return self.buffer[:self.buffer_pos].copy()
            else:
                # Return last N seconds
                num_samples = int(duration * self.stream.sample_rate)
                num_samples = min(num_samples, len(self.buffer))
                
                if self.buffer_full:
                    start_pos = (self.buffer_pos - num_samples) % len(self.buffer)
                    
                    if start_pos < self.buffer_pos:
                        return self.buffer[start_pos:self.buffer_pos].copy()
                    else:
                        return np.concatenate([
                            self.buffer[start_pos:],
                            self.buffer[:self.buffer_pos]
                        ])
                else:
                    start_pos = max(0, self.buffer_pos - num_samples)
                    return self.buffer[start_pos:self.buffer_pos].copy()


if __name__ == "__main__":
    # Test audio streaming
    print("Testing audio stream...")
    
    try:
        stream = AudioStream()
        
        if not stream.start():
            print("Failed to start audio stream")
            exit(1)
        
        print("Recording for 3 seconds...")
        time.sleep(3)
        
        # Get statistics
        stats = stream.get_statistics()
        print(f"Statistics: {stats}")
        
        # Read some audio
        audio = stream.read_chunk(duration=1.0)
        if audio is not None:
            print(f"Read {len(audio)} samples ({len(audio) / SAMPLE_RATE:.2f} seconds)")
        
        stream.stop()
        print("✓ Audio stream test passed")
    
    except Exception as e:
        print(f"✗ Audio stream test failed: {e}")
