"""
Find what's blocking the microphone.
"""

import subprocess
import sys

print("=" * 70)
print("FINDING PROCESSES USING MICROPHONE")
print("=" * 70)

print("\n1. Checking Windows audio processes...")
print("-" * 70)

# Common apps that use microphone
common_mic_apps = [
    "Teams", "Zoom", "Discord", "Skype", "chrome", "msedge", 
    "firefox", "obs", "obs64", "streamlabs", "spotify",
    "audiorelay", "voicemeeter", "whatsapp", "telegram",
    "slack", "webex"
]

try:
    # Get all running processes
    result = subprocess.run(
        ['powershell', '-Command', 'Get-Process | Select-Object Name, Id | Format-Table -Auto'],
        capture_output=True,
        text=True,
        timeout=10
    )
    
    running_processes = result.stdout.lower()
    
    found_suspects = []
    for app in common_mic_apps:
        if app.lower() in running_processes:
            found_suspects.append(app)
    
    if found_suspects:
        print("\n⚠ FOUND PROCESSES THAT MAY BE USING MICROPHONE:")
        for app in found_suspects:
            print(f"  - {app.upper()}")
        
        print("\n📌 ACTION REQUIRED:")
        print("   Close these applications and try again")
        print("\n   To force close (replace NAME with process name):")
        print("   taskkill /F /IM NAME.exe")
    else:
        print("\n✓ No common microphone-using apps detected")
        print("  (This doesn't mean nothing is using the mic though)")

except Exception as e:
    print(f"Could not scan processes: {e}")

print("\n" + "=" * 70)
print("2. MANUAL CHECKS REQUIRED:")
print("=" * 70)

print("""
A. Check Windows Privacy Settings:
   1. Press Win + I (open Settings)
   2. Go to: Privacy & Security > Microphone
   3. Enable ALL microphone options:
      ✓ Microphone access
      ✓ Let apps access your microphone
      ✓ Let desktop apps access your microphone

B. Check Sound Settings:
   1. Right-click speaker icon in taskbar
   2. Select "Sound settings"
   3. Click "More sound settings"
   4. Go to "Recording" tab
   5. Right-click your microphone
   6. Select "Properties"
   7. Go to "Advanced" tab
   8. Try different default formats (44100 Hz or 48000 Hz)
   9. Uncheck "Allow applications to take exclusive control"
   10. Click Apply

C. Restart Audio Service:
   Run in PowerShell as Administrator:
   """)

print("   Restart-Service audiosrv -Force")

print("""
D. Check Task Manager:
   1. Open Task Manager (Ctrl+Shift+Esc)
   2. Go to "Details" tab
   3. Look for processes using "System" or "svchost.exe"
   4. Check if any are related to audio

E. Reboot (Last Resort):
   Sometimes Windows locks the microphone until restart
""")

print("=" * 70)
print("\n💡 QUICKEST FIX TO TRY:")
print("=" * 70)
print("""
1. Open Task Manager (Ctrl+Shift+Esc)
2. End any Chrome/Edge/Teams/Zoom/Discord processes
3. Run: Restart-Service audiosrv -Force (as Administrator)
4. Try running: python test_microphone.py
""")

print("\n" + "=" * 70)
