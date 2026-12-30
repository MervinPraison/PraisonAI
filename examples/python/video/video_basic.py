# praisonai: skip=true
# Video generation with Google Veo on Vertex AI
# Requires: GOOGLE_APPLICATION_CREDENTIALS and VERTEXAI_PROJECT

from praisonaiagents import VideoAgent

agent = VideoAgent(llm="vertex_ai/veo-3.1-fast-generate-001")
video = agent.generate("A cat playing with yarn")
print(f"Video ID: {video.id}")
