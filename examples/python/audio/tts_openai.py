# praisonai: skip=true
from praisonaiagents import AudioAgent

agent = AudioAgent(llm="openai/gpt-audio-1.5")
agent.say("Hello world!", output="hello.mp3")
