# praisonai: skip=true
# Needs Google Vertex AI: set GOOGLE_APPLICATION_CREDENTIALS and VERTEXAI_PROJECT.
from praisonaiagents import VideoAgent

agent = VideoAgent(llm="vertex_ai/veo-3.1-generate-001")

# Generate video
video = agent.generate("A sunset timelapse", seconds="8", size="1920x1080", resolution="1080p")
print(f"Started: {video.id}")

# Wait and download
completed = agent.wait_for_completion(video.id)
if completed.status == "completed":
    agent.download(video.id, "sunset.mp4")

# List all videos
videos = agent.list()

# Models: vertex_ai/veo-3.1-generate-001, azure/sora-2, replicate/minimax/video-01
