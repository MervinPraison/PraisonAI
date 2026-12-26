from praisonaiagents import Agent

agent = Agent(instructions="""You are a helpful assistant.""", model="gpt-6-luna")
agent.launch(path="/ask", port=3030)