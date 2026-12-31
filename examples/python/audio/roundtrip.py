# praisonai: skip=true
from praisonaiagents import AudioAgent

# Text to Speech
tts = AudioAgent(llm="openai/gpt-audio-1.5")
tts.say("Hello!", output="hello.mp3")

# Speech to Text
stt = AudioAgent(llm="openai/gpt-transcribe")
text = stt.listen("hello.mp3")
print(text)
