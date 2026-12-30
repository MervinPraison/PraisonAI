import asyncio
from praisonaiagents import ImageAgent

async def main():
    agent = ImageAgent(name="ImageCreator", llm="openai/gpt-image-2.5-flare")

    result = await agent.agenerate("A cute baby sea otter playing with a laptop")
    result.save("otter.png")
    print("Saved otter.png")

if __name__ == "__main__":
    asyncio.run(main())
