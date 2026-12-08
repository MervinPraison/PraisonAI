"""Text-to-image LoRA fine-tuning of diffusion models (``task: image``)."""

TASK = {
    "names": ("image", "image-lora", "text-to-image", "diffusion-lora"),
    "trainer": "praisonai_train.train.image.trainer",
    "needs_unsloth": False,  # diffusers + peft; unsloth has no image generation
    "extra": "image",
    "summary": "LoRA for text-to-image diffusion models (SD 1.x/2.x, SDXL, SD3, Flux, Qwen-Image, PixArt)",
}
