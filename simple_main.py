"""
Simplified main.py - no diarization, just transcription
"""

import numpy as np
import signal
import sys
import logging
import time

from config import SAMPLE_RATE, MIN_CHUNK_DURATION
from stream import AudioStream
from transcription import Transcriber
from utils import VoiceActivityDetector, validate_microphone, get_audio_duration

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class SimpleTranscriptionSystem:
    def __init__(self):
        self.running = False
        self.audio_stream = None
        self.transcriber = None
        self.vad = None
        
    def setup(self):
        logger.info("Setting up...")
        
        if not validate_microphone():
            logger.error("No microphone")
            return False
        
        self.vad = VoiceActivityDetector()
        
        logger.info("Loading Whisper model (this takes 2-3 minutes first time)...")
        self.transcriber = Transcriber()
        if not self.transcriber.load_model():
            return False
        
        self.audio_stream = AudioStream()
        logger.info("Setup complete!")
        return True
    
    def start(self):
        if not self.audio_stream.start():
            return
        
        self.running = True
        
        print("\n" + "=" * 60)
        print("LISTENING - Speak into your microphone!")
        print("Press Ctrl+C to stop")
        print("=" * 60 + "\n")
        
        accumulated_audio = []
        last_speech_time = time.time()
        is_speaking = False
        
        try:
            while self.running:
                audio_chunk = self.audio_stream.read(timeout=0.5)
                
                if audio_chunk is None:
                    continue
                
                # Check energy level (simple VAD fallback)
                energy = np.sqrt(np.mean(audio_chunk ** 2))
                has_speech = energy > 0.01  # Threshold for speech
                
                if has_speech:
                    if not is_speaking:
                        print("[Detecting speech...]", end='', flush=True)
                        is_speaking = True
                    
                    accumulated_audio.append(audio_chunk)
                    last_speech_time = time.time()
                
                elif accumulated_audio:
                    silence_duration = time.time() - last_speech_time
                    
                    # Process after 1.2 seconds of silence
                    if silence_duration > 1.2:
                        print(" [Processing...]", flush=True)
                        
                        full_audio = np.concatenate(accumulated_audio)
                        duration = get_audio_duration(full_audio)
                        
                        if duration >= 0.5:  # At least 0.5 seconds
                            text = self.transcriber.transcribe(full_audio)
                            if text:
                                print(f"\n✓ Transcription: {text}\n")
                            else:
                                print(" [No speech detected]\n")
                        
                        accumulated_audio = []
                        is_speaking = False
        
        except KeyboardInterrupt:
            print("\n\nStopping...")
        finally:
            self.stop()
    
    def stop(self):
        self.running = False
        if self.audio_stream:
            self.audio_stream.stop()
        print("\nDone!")

def main():
    print("\n" + "=" * 60)
    print("SIMPLE TRANSCRIPTION SYSTEM")
    print("=" * 60)
    
    system = SimpleTranscriptionSystem()
    
    if not system.setup():
        sys.exit(1)
    
    system.start()

if __name__ == "__main__":
    main()
