"""
Workflow with Agents Example

Demonstrates using Agent instances directly as workflow steps.
Agents are automatically wrapped and executed in sequence.
"""

from praisonaiagents import AgentFlow, Agent

# Create agents
researcher = Agent(
    name="Researcher",
    role="Research Specialist",
    goal="Find accurate information",
    model="gpt-6-luna"
)

writer = Agent(
    name="Writer", 
    role="Content Writer",
    goal="Write engaging content",
    model="gpt-6-luna"
)

editor = Agent(
    name="Editor",
    role="Content Editor", 
    goal="Polish and improve content",
    model="gpt-6-luna"
)

# Create workflow with agents as steps
workflow = AgentFlow(
    name="Content Pipeline",
    steps=[researcher, writer, editor]
)

if __name__ == "__main__":
    # Run the workflow
    result = workflow.start(
        "Write a short paragraph about artificial intelligence")
    
    print(f"\nFinal output:\n{result['output']}")
