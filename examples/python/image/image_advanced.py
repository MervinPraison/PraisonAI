# praisonai: skip=true
from praisonaiagents import ImageAgent

agent = ImageAgent(llm="openai/gpt-image-2.5-flare")

# Generate with options
agent.generate("A futuristic city", size="1536x1024", quality="high").save("city.png")

# Edit image
agent.edit("photo.png", "Add a rainbow").save("edited.png")

# Generate variations
variations = agent.variation("photo.png", n=3)
for i in range(len(variations.images)):
    variations.save(f"variation-{i}.png", index=i)
