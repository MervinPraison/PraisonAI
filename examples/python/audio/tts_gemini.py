# praisonai: skip=true
# Tested with litellm 1.113.3 and 1.113.4. Older releases can add a second
# WAV header when Gemini already returns WAV bytes.
from praisonaiagents import AudioAgent

agent = AudioAgent(llm="gemini/gemini-3.8-flash-tts")
# Request "wav" so the saved file has a WAV header. With "pcm", LiteLLM
# returns raw 16-bit, 24 kHz mono samples; save those to a ".pcm" file instead.
agent.say("Hello world!", output="hello.wav", voice="Leda", response_format="wav")
