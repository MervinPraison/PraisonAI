from praisonaiagents import Agent

agent = Agent(
    instructions="You are a helpful assistant",
    model="gemini/gemini-3.8-flash",
    reflection=True)

agent.start("Why sky is Blue?")