"""
Speech transcription module using faster-whisper.
Converts audio to text with high accuracy and low hallucination.
"""

import numpy as np
import logging
from typing import List, Tuple, Optional, Dict
from faster_whisper import WhisperModel
import torch

from config import (
    SAMPLE_RATE,
    WHISPER_MODEL_SIZE,
    WHISPER_LANGUAGE,
    WHISPER_TEMPERATURE,
    WHISPER_BEAM_SIZE,
    WHISPER_BEST_OF,
    WHISPER_PATIENCE,
    WHISPER_VAD_FILTER,
    WHISPER_NO_SPEECH_THRESHOLD,
    DEVICE,
    COMPUTE_TYPE,
    MIN_TRANSCRIPTION_LENGTH
)
from utils import normalize_audio, get_audio_duration, remove_silence

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Transcriber:
    """
    Speech-to-text transcription using faster-whisper.
    Optimized for real-time performance with minimal hallucination.
    """
    
    def __init__(
        self,
        model_size: str = WHISPER_MODEL_SIZE,
        device: str = DEVICE,
        compute_type: str = COMPUTE_TYPE
    ):
        """
        Initialize transcriber.
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large, large-v2, large-v3)
            device: Device to use (cuda, cpu)
            compute_type: Compute type (float16, int8, etc.)
        """
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.model = None
        
        # Statistics
        self.total_segments_transcribed = 0
        self.total_audio_duration = 0.0
        self.total_processing_time = 0.0
        
        logger.info(f"Transcriber initialized: model={model_size}, device={device}, compute={compute_type}")
    
    def load_model(self) -> bool:
        """
        Load Whisper model.
        
        Returns:
            True if loaded successfully, False otherwise
        """
        if self.model is not None:
            logger.info("Transcription model already loaded")
            return True
        
        try:
            logger.info(f"Loading faster-whisper model: {self.model_size}")
            
            # Load model
            self.model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                download_root=None,  # Use default cache
                local_files_only=False
            )
            
            logger.info(f"Whisper model loaded successfully on {self.device}")
            return True
        
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            return False
    
    def transcribe(
        self,
        audio: np.ndarray,
        language: str = WHISPER_LANGUAGE,
        temperature: float = WHISPER_TEMPERATURE
    ) -> str:
        """
        Transcribe audio to text.
        
        Args:
            audio: Audio array (float32, normalized)
            language: Language code (e.g., 'en')
            temperature: Sampling temperature (0 for deterministic)
            
        Returns:
            Transcribed text
        """
        if self.model is None:
            logger.error("Transcription model not loaded")
            return ""
        
        # Validate audio
        if len(audio) == 0:
            return ""
        
        # Check audio duration
        duration = get_audio_duration(audio)
        
        if duration < 0.1:
            logger.debug(f"Audio too short for transcription: {duration:.2f}s")
            return ""
        
        try:
            # Normalize audio
            audio = normalize_audio(audio)
            
            # Remove leading/trailing silence
            audio = remove_silence(audio)
            
            if len(audio) == 0:
                return ""
            
            # Transcribe
            import time
            start_time = time.time()
            
            segments, info = self.model.transcribe(
                audio,
                language=language,
                beam_size=WHISPER_BEAM_SIZE,
                best_of=WHISPER_BEST_OF,
                patience=WHISPER_PATIENCE,
                temperature=temperature,
                vad_filter=WHISPER_VAD_FILTER,
                vad_parameters=dict(
                    threshold=0.5,
                    min_speech_duration_ms=250,
                    min_silence_duration_ms=100
                ),
                no_speech_threshold=WHISPER_NO_SPEECH_THRESHOLD,
                log_prob_threshold=-1.0,
                compression_ratio_threshold=2.4,
                condition_on_previous_text=False  # Reduce hallucination
            )
            
            # Collect transcription
            text_parts = []
            
            for segment in segments:
                text = segment.text.strip()
                
                # Skip empty or very short segments
                if len(text) >= MIN_TRANSCRIPTION_LENGTH:
                    text_parts.append(text)
            
            # Combine text
            full_text = " ".join(text_parts).strip()
            
            # Update statistics
            processing_time = time.time() - start_time
            self.total_segments_transcribed += 1
            self.total_audio_duration += duration
            self.total_processing_time += processing_time
            
            if full_text:
                logger.debug(f"Transcribed {duration:.2f}s in {processing_time:.2f}s: '{full_text[:50]}...'")
            
            return full_text
        
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return ""
    
    def transcribe_segments(
        self,
        segments: List[Tuple[np.ndarray, str, float, float]]
    ) -> List[Tuple[str, str]]:
        """
        Transcribe multiple audio segments with speaker labels.
        
        Args:
            segments: List of (audio, speaker_id, start_time, end_time) tuples
            
        Returns:
            List of (speaker_id, text) tuples
        """
        results = []
        
        for audio, speaker_id, start_time, end_time in segments:
            # Transcribe segment
            text = self.transcribe(audio)
            
            # Only add if transcription is not empty
            if text:
                results.append((speaker_id, text))
        
        return results
    
    def transcribe_with_timestamps(
        self,
        audio: np.ndarray,
        language: str = WHISPER_LANGUAGE
    ) -> List[Dict[str, any]]:
        """
        Transcribe audio with word-level timestamps.
        
        Args:
            audio: Audio array
            language: Language code
            
        Returns:
            List of segment dictionaries with timestamps
        """
        if self.model is None:
            logger.error("Transcription model not loaded")
            return []
        
        if len(audio) == 0:
            return []
        
        try:
            # Normalize audio
            audio = normalize_audio(audio)
            
            # Transcribe with word timestamps
            segments, info = self.model.transcribe(
                audio,
                language=language,
                beam_size=WHISPER_BEAM_SIZE,
                temperature=WHISPER_TEMPERATURE,
                vad_filter=WHISPER_VAD_FILTER,
                word_timestamps=True,
                condition_on_previous_text=False
            )
            
            # Collect segments with timestamps
            result = []
            
            for segment in segments:
                text = segment.text.strip()
                
                if len(text) >= MIN_TRANSCRIPTION_LENGTH:
                    result.append({
                        'start': segment.start,
                        'end': segment.end,
                        'text': text,
                        'words': [
                            {
                                'word': word.word,
                                'start': word.start,
                                'end': word.end,
                                'probability': word.probability
                            }
                            for word in segment.words
                        ] if hasattr(segment, 'words') and segment.words else []
                    })
            
            return result
        
        except Exception as e:
            logger.error(f"Transcription with timestamps failed: {e}")
            return []
    
    def get_statistics(self) -> Dict:
        """
        Get transcription statistics.
        
        Returns:
            Dictionary with statistics
        """
        rtf = 0.0  # Real-time factor
        
        if self.total_audio_duration > 0:
            rtf = self.total_processing_time / self.total_audio_duration
        
        return {
            'segments_transcribed': self.total_segments_transcribed,
            'total_audio_duration': self.total_audio_duration,
            'total_processing_time': self.total_processing_time,
            'real_time_factor': rtf,
            'average_speed': f"{rtf:.2f}x",
            'model_size': self.model_size,
            'device': self.device
        }
    
    def reset_statistics(self):
        """Reset statistics counters."""
        self.total_segments_transcribed = 0
        self.total_audio_duration = 0.0
        self.total_processing_time = 0.0
        logger.info("Transcription statistics reset")


class TranscriptionCache:
    """
    Cache for transcriptions to avoid duplicate processing.
    """
    
    def __init__(self, max_size: int = 1000):
        """
        Initialize transcription cache.
        
        Args:
            max_size: Maximum number of cached items
        """
        self.cache = {}
        self.max_size = max_size
        self.hits = 0
        self.misses = 0
    
    def _hash_audio(self, audio: np.ndarray) -> int:
        """
        Create hash of audio for cache key.
        
        Args:
            audio: Audio array
            
        Returns:
            Hash value
        """
        # Use first, middle, and last samples for hash
        if len(audio) < 3:
            return hash(audio.tobytes())
        
        sample_points = [
            audio[0],
            audio[len(audio) // 2],
            audio[-1],
            len(audio)
        ]
        
        return hash(tuple(sample_points))
    
    def get(self, audio: np.ndarray) -> Optional[str]:
        """
        Get cached transcription.
        
        Args:
            audio: Audio array
            
        Returns:
            Cached transcription or None
        """
        key = self._hash_audio(audio)
        
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        
        self.misses += 1
        return None
    
    def put(self, audio: np.ndarray, text: str):
        """
        Cache transcription.
        
        Args:
            audio: Audio array
            text: Transcription text
        """
        if len(self.cache) >= self.max_size:
            # Remove oldest item (simple FIFO)
            self.cache.pop(next(iter(self.cache)))
        
        key = self._hash_audio(audio)
        self.cache[key] = text
    
    def get_statistics(self) -> Dict:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with statistics
        """
        total_requests = self.hits + self.misses
        hit_rate = self.hits / total_requests if total_requests > 0 else 0.0
        
        return {
            'size': len(self.cache),
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': f"{hit_rate * 100:.1f}%"
        }
    
    def clear(self):
        """Clear cache."""
        self.cache.clear()
        self.hits = 0
        self.misses = 0


if __name__ == "__main__":
    # Test transcription
    print("Testing transcription...")
    
    try:
        transcriber = Transcriber()
        
        if not transcriber.load_model():
            print("✗ Failed to load transcription model")
            exit(1)
        
        # Create test audio (1 second of low-amplitude noise)
        # In real usage, this would be actual speech
        test_audio = np.random.randn(SAMPLE_RATE).astype(np.float32) * 0.01
        
        print("Running transcription on test audio (may return empty for noise)...")
        text = transcriber.transcribe(test_audio)
        
        if text:
            print(f"✓ Transcription: '{text}'")
        else:
            print("✓ Transcription completed (empty for test noise)")
        
        stats = transcriber.get_statistics()
        print(f"✓ Statistics: {stats}")
        
        print("\n✓ Transcription test passed")
    
    except Exception as e:
        print(f"✗ Transcription test failed: {e}")
        import traceback
        traceback.print_exc()
