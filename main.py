"""
Main orchestration module for real-time multi-speaker transcription system.
Coordinates audio streaming, diarization, and transcription.
"""

import numpy as np
import signal
import sys
import logging
import threading
import queue
import time
from typing import Optional, List, Tuple
from collections import deque

from config import (
    SAMPLE_RATE,
    MIN_CHUNK_DURATION,
    MAX_CHUNK_DURATION,
    PROCESSING_TIMEOUT,
    SHUTDOWN_GRACE_PERIOD,
    validate_config,
    OUTPUT_FORMAT
)
from stream import AudioStream
from diarization import SpeakerDiarizer
from transcription import Transcriber
from utils import (
    VoiceActivityDetector,
    validate_microphone,
    get_audio_duration,
    list_audio_devices
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RealtimeTranscriptionSystem:
    """
    Main system orchestrating real-time multi-speaker transcription.
    """
    
    def __init__(self):
        """Initialize the transcription system."""
        self.running = False
        self.shutdown_requested = False
        
        # Components
        self.audio_stream = None
        self.diarizer = None
        self.transcriber = None
        self.vad = None
        
        # Processing queue
        self.audio_buffer = deque()
        self.buffer_lock = threading.Lock()
        
        # Processing thread
        self.processing_thread = None
        
        # Statistics
        self.total_audio_processed = 0.0
        self.total_transcriptions = 0
        self.start_time = None
        
        # Recent transcriptions (for deduplication)
        self.recent_transcriptions = deque(maxlen=50)
        
        logger.info("RealtimeTranscriptionSystem initialized")
    
    def setup(self) -> bool:
        """
        Setup all components.
        
        Returns:
            True if setup successful, False otherwise
        """
        try:
            logger.info("Setting up transcription system...")
            
            # Validate configuration
            logger.info("Validating configuration...")
            validate_config()
            logger.info("✓ Configuration valid")
            
            # Validate microphone
            logger.info("Checking microphone...")
            if not validate_microphone():
                logger.error("No microphone available")
                return False
            logger.info("✓ Microphone available")
            
            # List available devices
            devices = list_audio_devices()
            logger.info(f"✓ Found {len(devices)} audio input device(s)")
            
            # Initialize VAD
            logger.info("Initializing Voice Activity Detection...")
            self.vad = VoiceActivityDetector()
            logger.info("✓ VAD initialized")
            
            # Initialize transcriber
            logger.info("Initializing transcription model...")
            self.transcriber = Transcriber()
            if not self.transcriber.load_model():
                logger.error("Failed to load transcription model")
                return False
            logger.info("✓ Transcription model loaded")
            
            # Initialize diarizer
            logger.info("Initializing speaker diarization...")
            self.diarizer = SpeakerDiarizer()
            if not self.diarizer.load_model():
                logger.error("Failed to load diarization model")
                logger.warning("Will continue without speaker diarization")
                # Don't fail - can continue with single speaker
            else:
                logger.info("✓ Diarization model loaded")
            
            # Initialize audio stream
            logger.info("Initializing audio stream...")
            self.audio_stream = AudioStream()
            logger.info("✓ Audio stream initialized")
            
            logger.info("✓✓✓ System setup complete ✓✓✓")
            return True
        
        except Exception as e:
            logger.error(f"Setup failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def start(self):
        """Start the transcription system."""
        if self.running:
            logger.warning("System already running")
            return
        
        try:
            logger.info("Starting transcription system...")
            
            # Start audio stream
            if not self.audio_stream.start():
                logger.error("Failed to start audio stream")
                return
            
            # Start processing thread
            self.running = True
            self.start_time = time.time()
            self.processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
            self.processing_thread.start()
            
            logger.info("✓ System started")
            logger.info("=" * 60)
            logger.info("LISTENING - Speak into your microphone")
            logger.info("Press Ctrl+C to stop")
            logger.info("=" * 60)
            
            # Main loop - accumulate audio
            self._audio_capture_loop()
        
        except KeyboardInterrupt:
            logger.info("\nShutdown requested by user")
        except Exception as e:
            logger.error(f"Error in main loop: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.stop()
    
    def _audio_capture_loop(self):
        """
        Main audio capture loop.
        Accumulates audio and adds to buffer when speech is detected.
        """
        accumulated_audio = []
        silence_duration = 0.0
        last_speech_time = time.time()
        
        while self.running and not self.shutdown_requested:
            try:
                # Read audio from stream
                audio_chunk = self.audio_stream.read(timeout=0.5)
                
                if audio_chunk is None:
                    continue
                
                # Detect speech in chunk
                speech_segments = self.vad.detect_speech_segments(
                    (audio_chunk * 32767).astype(np.int16)
                )
                
                if speech_segments:
                    # Speech detected
                    accumulated_audio.append(audio_chunk)
                    last_speech_time = time.time()
                    silence_duration = 0.0
                else:
                    # No speech - track silence
                    silence_duration = time.time() - last_speech_time
                    
                    # If we have accumulated audio and silence is long enough, process it
                    if accumulated_audio and silence_duration > 0.8:
                        # Concatenate accumulated audio
                        full_audio = np.concatenate(accumulated_audio)
                        audio_duration = get_audio_duration(full_audio)
                        
                        # Only process if duration is reasonable
                        if MIN_CHUNK_DURATION <= audio_duration <= MAX_CHUNK_DURATION:
                            # Add to processing buffer
                            with self.buffer_lock:
                                self.audio_buffer.append(full_audio)
                            
                            logger.debug(f"Added {audio_duration:.2f}s audio chunk to buffer")
                        
                        # Reset accumulator
                        accumulated_audio = []
                    elif accumulated_audio:
                        # Still accumulating
                        accumulated_audio.append(audio_chunk)
                        
                        # Check if accumulated audio is getting too long
                        if len(accumulated_audio) > 0:
                            total_duration = sum(len(a) for a in accumulated_audio) / SAMPLE_RATE
                            
                            if total_duration >= MAX_CHUNK_DURATION:
                                # Process what we have
                                full_audio = np.concatenate(accumulated_audio)
                                
                                with self.buffer_lock:
                                    self.audio_buffer.append(full_audio)
                                
                                accumulated_audio = []
            
            except Exception as e:
                logger.error(f"Error in audio capture loop: {e}")
                time.sleep(0.1)
    
    def _processing_loop(self):
        """
        Processing loop that handles diarization and transcription.
        Runs in separate thread.
        """
        logger.info("Processing thread started")
        
        while self.running and not self.shutdown_requested:
            try:
                # Check if there's audio to process
                audio_to_process = None
                
                with self.buffer_lock:
                    if self.audio_buffer:
                        audio_to_process = self.audio_buffer.popleft()
                
                if audio_to_process is None:
                    time.sleep(0.1)
                    continue
                
                # Process the audio
                self._process_audio_chunk(audio_to_process)
            
            except Exception as e:
                logger.error(f"Error in processing loop: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(0.1)
        
        logger.info("Processing thread stopped")
    
    def _process_audio_chunk(self, audio: np.ndarray):
        """
        Process a single audio chunk (diarize + transcribe).
        
        Args:
            audio: Audio array to process
        """
        try:
            duration = get_audio_duration(audio)
            logger.debug(f"Processing {duration:.2f}s audio chunk...")
            
            # Perform diarization and segmentation
            if self.diarizer and self.diarizer.pipeline:
                segments = self.diarizer.diarize_and_segment(audio)
            else:
                # Fallback: treat entire audio as single speaker
                segments = [(audio, "Person 1", 0.0, duration)]
            
            if not segments:
                logger.debug("No segments detected")
                return
            
            # Transcribe each segment
            for audio_segment, speaker_id, start_time, end_time in segments:
                segment_duration = get_audio_duration(audio_segment)
                
                # Skip very short segments
                if segment_duration < 0.5:
                    continue
                
                # Transcribe
                text = self.transcriber.transcribe(audio_segment)
                
                if text:
                    # Check for duplicates
                    if not self._is_duplicate(text):
                        # Output transcription
                        self._output_transcription(speaker_id, text)
                        
                        # Track recent transcriptions
                        self.recent_transcriptions.append(text.lower())
                        
                        # Update statistics
                        self.total_transcriptions += 1
            
            # Update statistics
            self.total_audio_processed += duration
        
        except Exception as e:
            logger.error(f"Error processing audio chunk: {e}")
            import traceback
            traceback.print_exc()
    
    def _is_duplicate(self, text: str) -> bool:
        """
        Check if transcription is a duplicate of recent transcriptions.
        
        Args:
            text: Transcription text
            
        Returns:
            True if duplicate, False otherwise
        """
        text_lower = text.lower().strip()
        
        # Check against recent transcriptions
        for recent in self.recent_transcriptions:
            if text_lower == recent:
                return True
            
            # Check for high similarity (simple substring check)
            if len(text_lower) > 20:
                if text_lower in recent or recent in text_lower:
                    return True
        
        return False
    
    def _output_transcription(self, speaker_id: str, text: str):
        """
        Output transcription to console.
        
        Args:
            speaker_id: Speaker ID (e.g., "Person 1")
            text: Transcription text
        """
        output = OUTPUT_FORMAT.format(speaker_id=speaker_id, text=text)
        print(output)
        sys.stdout.flush()
    
    def stop(self):
        """Stop the transcription system."""
        if not self.running:
            return
        
        logger.info("Stopping transcription system...")
        
        # Signal shutdown
        self.running = False
        self.shutdown_requested = True
        
        # Stop audio stream
        if self.audio_stream:
            self.audio_stream.stop()
        
        # Wait for processing thread
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=SHUTDOWN_GRACE_PERIOD)
        
        # Print statistics
        self._print_statistics()
        
        logger.info("✓ System stopped")
    
    def _print_statistics(self):
        """Print system statistics."""
        if self.start_time is None:
            return
        
        runtime = time.time() - self.start_time
        
        print("\n" + "=" * 60)
        print("SESSION STATISTICS")
        print("=" * 60)
        print(f"Runtime: {runtime:.1f}s")
        print(f"Audio processed: {self.total_audio_processed:.1f}s")
        print(f"Total transcriptions: {self.total_transcriptions}")
        
        if self.audio_stream:
            stream_stats = self.audio_stream.get_statistics()
            print(f"Frames captured: {stream_stats['frames_captured']}")
            print(f"Frames dropped: {stream_stats['frames_dropped']}")
        
        if self.transcriber:
            trans_stats = self.transcriber.get_statistics()
            print(f"Transcription speed: {trans_stats['average_speed']}")
        
        if self.diarizer:
            diar_stats = self.diarizer.get_statistics()
            print(f"Unique speakers: {diar_stats['unique_speakers']}")
            
            if diar_stats['speaker_mapping']:
                print("\nSpeaker Mapping:")
                for pyannote_id, person_id in diar_stats['speaker_mapping'].items():
                    print(f"  {person_id}")
        
        print("=" * 60)


def signal_handler(signum, frame):
    """Handle shutdown signals."""
    logger.info("\nReceived shutdown signal")
    sys.exit(0)


def main():
    """Main entry point."""
    # Setup signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        # Print header
        print("\n" + "=" * 60)
        print("REAL-TIME MULTI-SPEAKER TRANSCRIPTION SYSTEM")
        print("=" * 60)
        print()
        
        # Create system
        system = RealtimeTranscriptionSystem()
        
        # Setup
        if not system.setup():
            logger.error("System setup failed")
            sys.exit(1)
        
        # Start
        system.start()
    
    except KeyboardInterrupt:
        logger.info("\nShutdown requested")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
