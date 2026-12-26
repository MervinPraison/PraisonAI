# praisonai: skip=true
# Needs Google Vertex AI: set GOOGLE_APPLICATION_CREDENTIALS and VERTEXAI_PROJECT.
from praisonaiagents import VideoAgent

agent = VideoAgent(llm="vertex_ai/veo-3.1-generate-001")
video = agent.generate("Ocean waves at sunset")
print(video.id)
