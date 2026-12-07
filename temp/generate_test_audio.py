import subprocess
from pathlib import Path

temp_dir = Path(__file__).resolve().parent

def generate_tts(text: str, filename: str):
    out_path = str(temp_dir / filename)
    ps_cmd = (
        f"Add-Type -AssemblyName System.Speech; "
        f"$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$synth.SetOutputToWaveFile('{out_path}'); "
        f"$synth.Speak('{text}'); "
        f"$synth.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True)
    print(f"Generated {filename}")

generate_tts("Hello, this is a student answering the exam questions.", "speech.wav")
generate_tts("Candidate one says what is the solution. Candidate two replies option C.", "conversation.wav")
generate_tts("Can you hear me whispering, please help me with question five.", "whisper.wav")
