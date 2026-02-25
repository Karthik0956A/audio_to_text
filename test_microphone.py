"""
Test script to diagnose microphone issues.
Run this before main.py to check if your microphone is working.
"""

import sounddevice as sd
import numpy as np

def test_microphone():
    """Test microphone access and list available devices."""
    
    print("=" * 60)
    print("MICROPHONE TEST")
    print("=" * 60)
    
    # Test 1: List all devices
    print("\n1. Listing audio devices...")
    try:
        devices = sd.query_devices()
        print(f"\nFound {len(devices)} audio device(s):")
        
        for i, device in enumerate(devices):
            if device['max_input_channels'] > 0:
                print(f"\n  Device {i}: {device['name']}")
                print(f"    Input channels: {device['max_input_channels']}")
                print(f"    Sample rate: {device['default_samplerate']} Hz")
        
        print("\n✓ Device listing successful")
    except Exception as e:
        print(f"\n✗ Failed to list devices: {e}")
        return False
    
    # Test 2: Check default input device
    print("\n2. Checking default input device...")
    try:
        default_device = sd.query_devices(kind='input')
        print(f"\n  Default input: {default_device['name']}")
        print(f"  Channels: {default_device['max_input_channels']}")
        print(f"  Sample rate: {default_device['default_samplerate']} Hz")
        print("\n✓ Default input device found")
    except Exception as e:
        print(f"\n✗ No default input device: {e}")
        print("\nPossible issues:")
        print("  - No microphone connected")
        print("  - Microphone disabled in Windows Sound settings")
        return False
    
    # Test 3: Try to record audio
    print("\n3. Testing microphone recording (3 seconds)...")
    try:
        print("  Recording...")
        duration = 3  # seconds
        sample_rate = 16000
        
        recording = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype='float32'
        )
        sd.wait()  # Wait for recording to finish
        
        # Check if we got audio
        max_amplitude = np.max(np.abs(recording))
        print(f"\n  Recording complete!")
        print(f"  Max amplitude: {max_amplitude:.4f}")
        
        if max_amplitude < 0.001:
            print("\n⚠ Warning: Very low audio level detected")
            print("  Your microphone might be muted or volume is very low")
            print("  Check Windows Sound settings: Right-click speaker icon > Sounds > Recording")
        elif max_amplitude > 0.01:
            print("\n✓ Microphone is working! Audio detected.")
        else:
            print("\n✓ Microphone accessible (speak louder for better detection)")
        
        return True
        
    except sd.PortAudioError as e:
        print(f"\n✗ PortAudio error: {e}")
        print("\nCommon causes:")
        print("  1. Another application is using the microphone")
        print("     → Close: Teams, Zoom, Discord, Skype, OBS, etc.")
        print("  2. No microphone permission")
        print("     → Go to: Settings > Privacy & Security > Microphone")
        print("     → Enable 'Let apps access your microphone'")
        print("     → Enable 'Let desktop apps access your microphone'")
        print("  3. Microphone driver issue")
        print("     → Try: Device Manager > Audio inputs > Update driver")
        return False
        
    except Exception as e:
        print(f"\n✗ Recording test failed: {e}")
        return False
    
    finally:
        print("\n" + "=" * 60)


if __name__ == "__main__":
    success = test_microphone()
    
    if success:
        print("\n✓✓✓ All tests passed! ✓✓✓")
        print("\nYou can now run: python main.py")
    else:
        print("\n✗✗✗ Microphone test failed ✗✗✗")
        print("\nFollow the troubleshooting steps above, then run this test again.")
    
    print()
