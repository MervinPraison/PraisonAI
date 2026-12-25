# praisonai: skip=true
from praisonaiagents import AudioAgent

agent = AudioAgent(llm="openai/gpt-audio-1.5")
agent.speech("Hello!", voice="nova", speed=1.2, output="hello.mp3")

# Voices: alloy, echo, fable, onyx, nova, shimmer
# Models: openai/gpt-audio-1.5
