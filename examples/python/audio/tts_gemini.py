# praisonai: skip=true
from praisonaiagents import AudioAgent

agent = AudioAgent(llm="gemini/gemini-3.8-flash-tts")
agent.say("Hello world!", output="hello.mp3", voice="leda")
