# praisonai: skip=true
"""
Images Capability Example

Demonstrates image generation using PraisonAI capabilities.
"""

from praisonai.capabilities import image_generate

print("=== Image Generation ===")
result = image_generate(
    prompt="A simple blue circle on a white background",
    model="gpt-image-2.5-flare",
    size="1024x1024",
    quality="low",
    n=1
)
print(f"Images generated: {len(result)}")
if result:
    print(f"Saved to: {result[0].save('blue_circle.png')}")
