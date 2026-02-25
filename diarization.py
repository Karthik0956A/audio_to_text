"""
Speaker diarization module using pyannote.audio.
Identifies "who spoke when" in audio segments.
"""

import numpy as np
import torch
import logging
from typing import List, Tuple, Dict, Optional
import tempfile
import os
from pyannote.audio import Pipeline
from pyannote.core import Annotation, Segment
import soundfile as sf

from config import (
    SAMPLE_RATE,
    PYANNOTE_MODEL,
    HF_TOKEN,
    MIN_SPEAKERS,
    MAX_SPEAKERS,
    DEVICE
)
from utils import normalize_audio, get_audio_duration

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SpeakerDiarizer:
    """
    Speaker diarization using pyannote.audio.
    Detects and tracks multiple speakers in audio.
    """
    
    def __init__(self, hf_token: Optional[str] = None):
        """
        Initialize speaker diarization pipeline.
        
        Args:
            hf_token: HuggingFace API token (required for pyannote models)
        """
        self.hf_token = hf_token or HF_TOKEN
        self.pipeline = None
        self.device = DEVICE
        
        # Speaker tracking
        self.speaker_mapping = {}  # Maps pyannote speaker IDs to Person IDs
        self.next_person_id = 1
        
        # Statistics
        self.total_segments_processed = 0
        self.unique_speakers_detected = 0
        
        logger.info(f"SpeakerDiarizer initialized on device: {self.device}")
    
    def load_model(self) -> bool:
        """
        Load pyannote diarization pipeline.
        
        Returns:
            True if loaded successfully, False otherwise
        """
        if self.pipeline is not None:
            logger.info("Diarization pipeline already loaded")
            return True
        
        if self.hf_token is None:
            logger.error("HuggingFace token not provided. Set HF_TOKEN environment variable.")
            return False
        
        try:
            logger.info(f"Loading pyannote pipeline: {PYANNOTE_MODEL}")
            
            # Load pipeline with authentication (updated parameter name)
            self.pipeline = Pipeline.from_pretrained(
                PYANNOTE_MODEL,
                token=self.hf_token  # Changed from use_auth_token to token
            )
            
            # Move to appropriate device
            if self.device == "cuda":
                self.pipeline = self.pipeline.to(torch.device("cuda"))
                logger.info("Diarization pipeline loaded on GPU")
            else:
                logger.info("Diarization pipeline loaded on CPU")
            
            return True
        
        except Exception as e:
            logger.error(f"Failed to load diarization pipeline: {e}")
            logger.error("Make sure you have accepted the terms at: https://huggingface.co/pyannote/speaker-diarization-3.1")
            return False
    
    def diarize(
        self,
        audio: np.ndarray,
        num_speakers: Optional[int] = None,
        min_speakers: int = MIN_SPEAKERS,
        max_speakers: int = MAX_SPEAKERS
    ) -> List[Tuple[float, float, str]]:
        """
        Perform speaker diarization on audio segment.
        
        Args:
            audio: Audio array (float32, normalized)
            num_speakers: Known number of speakers (None for automatic)
            min_speakers: Minimum number of speakers
            max_speakers: Maximum number of speakers
            
        Returns:
            List of (start_time, end_time, speaker_id) tuples
        """
        if self.pipeline is None:
            logger.error("Diarization pipeline not loaded")
            return []
        
        # Validate audio
        if len(audio) == 0:
            logger.warning("Empty audio provided for diarization")
            return []
        
        duration = get_audio_duration(audio)
        
        if duration < 0.5:
            logger.debug(f"Audio too short for diarization: {duration:.2f}s")
            # Return single speaker for entire duration
            return [(0.0, duration, self._get_person_id("SPEAKER_00"))]
        
        try:
            # Normalize audio
            audio = normalize_audio(audio)
            
            # Save to temporary file (pyannote requires file input)
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                tmp_filename = tmp_file.name
            
            try:
                # Write audio to file
                sf.write(tmp_filename, audio, SAMPLE_RATE)
                
                # Run diarization
                if num_speakers is not None:
                    diarization = self.pipeline(
                        tmp_filename,
                        num_speakers=num_speakers
                    )
                else:
                    diarization = self.pipeline(
                        tmp_filename,
                        min_speakers=min_speakers,
                        max_speakers=max_speakers
                    )
                
                # Extract segments
                segments = self._extract_segments(diarization)
                
                # Update statistics
                self.total_segments_processed += len(segments)
                
                return segments
            
            finally:
                # Clean up temporary file
                try:
                    os.unlink(tmp_filename)
                except Exception:
                    pass
        
        except Exception as e:
            logger.error(f"Diarization failed: {e}")
            # Fallback: return entire audio as single speaker
            duration = get_audio_duration(audio)
            return [(0.0, duration, self._get_person_id("SPEAKER_00"))]
    
    def _extract_segments(self, diarization: Annotation) -> List[Tuple[float, float, str]]:
        """
        Extract speaker segments from pyannote annotation.
        
        Args:
            diarization: Pyannote annotation object
            
        Returns:
            List of (start, end, person_id) tuples
        """
        segments = []
        
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            start_time = turn.start
            end_time = turn.end
            
            # Map to person ID
            person_id = self._get_person_id(speaker)
            
            segments.append((start_time, end_time, person_id))
        
        # Sort by start time
        segments.sort(key=lambda x: x[0])
        
        return segments
    
    def _get_person_id(self, speaker_label: str) -> str:
        """
        Map pyannote speaker label to Person ID.
        Creates new mapping if speaker is new.
        
        Args:
            speaker_label: Speaker label from pyannote
            
        Returns:
            Person ID string (e.g., "Person 1")
        """
        if speaker_label not in self.speaker_mapping:
            person_id = f"Person {self.next_person_id}"
            self.speaker_mapping[speaker_label] = person_id
            self.next_person_id += 1
            self.unique_speakers_detected += 1
            
            logger.info(f"New speaker detected: {speaker_label} -> {person_id}")
        
        return self.speaker_mapping[speaker_label]
    
    def reset_speaker_mapping(self):
        """Reset speaker mapping to start fresh."""
        self.speaker_mapping.clear()
        self.next_person_id = 1
        logger.info("Speaker mapping reset")
    
    def get_speaker_count(self) -> int:
        """
        Get number of unique speakers detected so far.
        
        Returns:
            Number of speakers
        """
        return len(self.speaker_mapping)
    
    def get_statistics(self) -> Dict:
        """
        Get diarization statistics.
        
        Returns:
            Dictionary with statistics
        """
        return {
            'unique_speakers': self.unique_speakers_detected,
            'total_segments': self.total_segments_processed,
            'current_speakers': self.get_speaker_count(),
            'speaker_mapping': self.speaker_mapping.copy()
        }
    
    def merge_overlapping_segments(
        self,
        segments: List[Tuple[float, float, str]],
        tolerance: float = 0.1
    ) -> List[Tuple[float, float, str]]:
        """
        Merge overlapping or consecutive segments from same speaker.
        
        Args:
            segments: List of (start, end, speaker) tuples
            tolerance: Maximum gap to merge (seconds)
            
        Returns:
            Merged segments
        """
        if not segments:
            return []
        
        # Sort by start time
        segments = sorted(segments, key=lambda x: x[0])
        
        merged = [segments[0]]
        
        for current in segments[1:]:
            prev_start, prev_end, prev_speaker = merged[-1]
            curr_start, curr_end, curr_speaker = current
            
            # Check if same speaker and overlapping/close
            if curr_speaker == prev_speaker and (curr_start - prev_end) <= tolerance:
                # Merge segments
                merged[-1] = (prev_start, max(prev_end, curr_end), prev_speaker)
            else:
                merged.append(current)
        
        return merged
    
    def segment_by_speaker(
        self,
        audio: np.ndarray,
        segments: List[Tuple[float, float, str]]
    ) -> List[Tuple[np.ndarray, str, float, float]]:
        """
        Split audio into chunks by speaker segments.
        
        Args:
            audio: Full audio array
            segments: Diarization segments
            
        Returns:
            List of (audio_chunk, speaker_id, start_time, end_time) tuples
        """
        result = []
        
        for start_time, end_time, speaker_id in segments:
            # Convert time to samples
            start_sample = int(start_time * SAMPLE_RATE)
            end_sample = int(end_time * SAMPLE_RATE)
            
            # Clip to audio bounds
            start_sample = max(0, start_sample)
            end_sample = min(len(audio), end_sample)
            
            if end_sample <= start_sample:
                continue
            
            # Extract audio chunk
            audio_chunk = audio[start_sample:end_sample]
            
            if len(audio_chunk) > 0:
                result.append((audio_chunk, speaker_id, start_time, end_time))
        
        return result
    
    def diarize_and_segment(
        self,
        audio: np.ndarray,
        num_speakers: Optional[int] = None
    ) -> List[Tuple[np.ndarray, str, float, float]]:
        """
        Perform diarization and segment audio by speaker in one call.
        
        Args:
            audio: Audio array
            num_speakers: Known number of speakers (None for automatic)
            
        Returns:
            List of (audio_chunk, speaker_id, start_time, end_time) tuples
        """
        # Perform diarization
        segments = self.diarize(audio, num_speakers=num_speakers)
        
        if not segments:
            return []
        
        # Merge consecutive segments from same speaker
        segments = self.merge_overlapping_segments(segments)
        
        # Segment audio by speaker
        result = self.segment_by_speaker(audio, segments)
        
        return result


class SimpleSpeakerTracker:
    """
    Simplified speaker tracking without full diarization.
    Uses heuristics for quick speaker change detection.
    Fallback when pyannote is not available or too slow.
    """
    
    def __init__(self):
        """Initialize simple speaker tracker."""
        self.current_speaker_id = "Person 1"
        self.speaker_embeddings = []
        logger.info("SimpleSpeakerTracker initialized (fallback mode)")
    
    def track(
        self,
        audio: np.ndarray
    ) -> List[Tuple[float, float, str]]:
        """
        Simple speaker tracking (returns single speaker for entire audio).
        
        Args:
            audio: Audio array
            
        Returns:
            List with single segment covering entire audio
        """
        duration = get_audio_duration(audio)
        return [(0.0, duration, self.current_speaker_id)]


if __name__ == "__main__":
    # Test diarization
    print("Testing speaker diarization...")
    
    try:
        diarizer = SpeakerDiarizer()
        
        if not diarizer.load_model():
            print("✗ Failed to load diarization model")
            print("  Make sure HF_TOKEN environment variable is set")
            exit(1)
        
        # Create test audio (1 second of noise)
        test_audio = np.random.randn(SAMPLE_RATE).astype(np.float32) * 0.1
        
        print("Running diarization on test audio...")
        segments = diarizer.diarize(test_audio)
        
        print(f"✓ Diarization completed: {len(segments)} segments")
        
        for start, end, speaker in segments:
            print(f"  {start:.2f}s - {end:.2f}s: {speaker}")
        
        stats = diarizer.get_statistics()
        print(f"✓ Statistics: {stats}")
        
        print("\n✓ Diarization test passed")
    
    except Exception as e:
        print(f"✗ Diarization test failed: {e}")
        import traceback
        traceback.print_exc()
