# praisonai: skip=true
from praisonaiagents import AudioAgent

agent = AudioAgent(llm="gemini/gemini-3.8-flash-tts")
# Gemini returns WAV bytes. On the supported LiteLLM range, "pcm" passes
# them through without wrapping them in a second WAV header.
agent.say("Hello world!", output="hello.wav", voice="Leda", response_format="pcm")
