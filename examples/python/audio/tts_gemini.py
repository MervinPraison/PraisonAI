# praisonai: skip=true
import wave
from pathlib import Path

from praisonaiagents import AudioAgent

agent = AudioAgent(llm="gemini/gemini-3.8-flash-tts")
response = agent.speech("Hello world!", voice="Leda", response_format="pcm")
audio = response.read()
output = Path("hello.wav")

# LiteLLM can return a WAV container or raw 16-bit, 24 kHz mono PCM.
if audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
    output.write_bytes(audio)
else:
    with wave.open(str(output), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(audio)
