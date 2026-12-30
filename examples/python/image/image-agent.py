from praisonaiagents import ImageAgent

agent = ImageAgent(llm="openai/gpt-image-2.5-flare")

agent.generate("A cute baby sea otter playing with a laptop").save("otter.png")
print("Saved otter.png")
