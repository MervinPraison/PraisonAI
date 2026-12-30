"""
Basic example of using Google Vertex AI with PraisonAI
"""

import os

from praisonaiagents import Agent

# Current Gemini models are served from "global", "us" and "eu", not from every region
os.environ.setdefault("VERTEXAI_LOCATION", os.environ.get("VERTEX_LOCATION", "global"))

# Initialize Agent with Google Vertex AI
agent = Agent(
    instructions="You are a helpful assistant",
    model="vertex_ai/gemini-3.8-flash",
)

# Example conversation
response = agent.start("Hello! Can you help me with a research task?")

# Example with research and analysis
research_task = """
Research and provide insights on the latest developments in 
renewable energy technology, focusing on solar and wind power innovations.
"""

response = agent.start(research_task)

# Example with multimodal capabilities (text-based for now)
multimodal_task = """
Describe how you would analyze an image of a city skyline 
and provide insights about urban development patterns.
"""

response = agent.start(multimodal_task) 