# praisonai: skip=true
from praisonaiagents import Agent, MCP

qa_agent = Agent(
    instructions="""You are a Question Answering Agent.""",
    model="openai/gpt-6-luna",
    tools=MCP("http://localhost:8080/agents/sse")
)

qa_agent.start("AI in 2025")