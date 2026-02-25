"""
meeting.py - Unified CLI entry point combining face recognition + meeting audio processing.

Workflow
--------
  1. Capture face from webcam → identify or register the participant.
  2. Record meeting audio.
  3. Transcribe with Whisper.
  4. Summarise with BART.
  5. Store {name, summary, date} in MongoDB (meetings collection).
  6. Optionally update the face record summary in the faces collection.
  7. Delete all temp files.

Usage
-----
  python meeting.py                            # full interactive mode
  python meeting.py --duration 120             # 2-minute recording
  python meeting.py --no-face                  # skip face recognition
  python meeting.py --name "Alice" --duration 60
  python meeting.py --help
"""

import whisper

model = whisper.load_model("turbo")
result = model.transcribe("./audio.mp3")
print(result["text"])