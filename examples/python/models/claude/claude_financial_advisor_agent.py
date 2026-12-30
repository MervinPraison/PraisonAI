from praisonaiagents import Agent

agent = Agent(
    instructions="You are a financial advisor AI agent. "
                "Help users understand financial concepts, analyze investment opportunities, "
                "and provide guidance on personal finance, budgeting, and financial planning. "
                "Note: This is for educational purposes only, not financial advice.",
    model="anthropic/claude-sonnet-5-5"
)

response = agent.start("Hello! I'm your financial advisor assistant. "
                      "How can I help you understand financial concepts today?") 