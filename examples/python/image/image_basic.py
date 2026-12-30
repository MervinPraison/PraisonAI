# praisonai: skip=true
# Image generation with OpenAI
# Requires: export OPENAI_API_KEY=your-key

from praisonaiagents import ImageAgent

agent = ImageAgent(llm="openai/gpt-image-2.5-flare")
agent.generate("A sunset over mountains").save("sunset.png")
