"""
RouteLLM Integration Example

Route requests between strong and weak models to optimize cost.

Prerequisites:
1. pip install routellm
2. export OPENAI_API_KEY=your-api-key
3. Start RouteLLM server:
   python -m routellm.openai_server \
     --routers mf \
     --strong-model gpt-6.1-terra \
     --weak-model gpt-6-luna \
     --port 6060
"""

from praisonaiagents import Agent

# Basic usage with RouteLLM routing
agent = Agent(
    instructions="You are a helpful assistant.",
    model="router-mf-0.5",
    base_url="http://localhost:6060/v1"
)

response = agent.chat("What is 2+2?")
print(response)
