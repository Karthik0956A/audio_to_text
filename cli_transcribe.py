"""
Simple CLI tool for audio transcription

Usage:
    python cli_transcribe.py <audio_file> [options]

Examples:
    python cli_transcribe.py meeting.mp3
    python cli_transcribe.py interview.wav --model small --timestamps
    python cli_transcribe.py spanish.mp3 --translate
    python cli_transcribe.py lecture.m4a --output lecture.txt
"""

import argparse
import sys
from pathlib import Path
from audio_transcriber import AudioTranscriber


def main():
    parser = argparse.ArgumentParser(
        description='Transcribe audio files to text using OpenAI Whisper',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli_transcribe.py meeting.mp3
  python cli_transcribe.py interview.wav --model small --timestamps
  python cli_transcribe.py spanish.mp3 --translate
  python cli_transcribe.py lecture.m4a --output lecture.txt --format json
        """
    )
    
    parser.add_argument(
        'audio_file',
        type=str,
        help='Path to the audio file to transcribe'
    )
    
    parser.add_argument(
        '-m', '--model',
        type=str,
        default='base',
        choices=['tiny', 'base', 'small', 'medium', 'large'],
        help='Whisper model to use (default: base)'
    )
    
    parser.add_argument(
        '-l', '--language',
        type=str,
        default=None,
        help='Language code (e.g., en, es, fr). Auto-detect if not specified.'
    )
    
    parser.add_argument(
        '-t', '--translate',
        action='store_true',
        help='Translate audio to English (instead of transcribing)'
    )
    
    parser.add_argument(
        '--timestamps',
        action='store_true',
        help='Include timestamps in the output'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Output file path. If not specified, prints to stdout.'
    )
    
    parser.add_argument(
        '-f', '--format',
        type=str,
        default='txt',
        choices=['txt', 'json'],
        help='Output format (default: txt)'
    )
    
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Print detailed progress information'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to run on (default: cpu)'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    audio_path = Path(args.audio_file)
    if not audio_path.exists():
        print(f"Error: Audio file not found: {args.audio_file}", file=sys.stderr)
        sys.exit(1)
    
    # Determine task
    task = 'translate' if args.translate else 'transcribe'
    
    try:
        # Initialize transcriber
        if args.verbose:
            print(f"Initializing Whisper model '{args.model}'...")
        
        transcriber = AudioTranscriber(model_name=args.model, device=args.device)
        
        # Transcribe
        if args.output:
            # Save to file
            output_path = transcriber.save_transcription(
                file_path=args.audio_file,
                output_path=args.output,
                task=task,
                language=args.language,
                include_timestamps=args.timestamps,
                format=args.format,
                verbose=args.verbose
            )
            print(f"\nTranscription saved to: {output_path}")
        
        else:
            # Print to stdout
            if args.format == 'json':
                import json
                result = transcriber.transcribe_with_details(
                    file_path=args.audio_file,
                    task=task,
                    language=args.language,
                    verbose=args.verbose
                )
                print(json.dumps(result, indent=2, ensure_ascii=False))
            
            else:
                text = transcriber.transcribe_audio(
                    file_path=args.audio_file,
                    task=task,
                    language=args.language,
                    include_timestamps=args.timestamps,
                    verbose=args.verbose
                )
                print("\n" + "="*70)
                print("TRANSCRIPTION")
                print("="*70)
                print(text)
                print("="*70)
    
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
