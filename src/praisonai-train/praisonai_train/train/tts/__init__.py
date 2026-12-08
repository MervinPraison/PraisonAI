"""Text-to-speech fine-tuning (``task: tts``)."""

TASK = {
    "names": ("tts", "text-to-speech", "speech-synthesis"),
    "trainer": "praisonai_train.train.tts.trainer",
    "needs_unsloth": False,  # transformers + peft; uses unsloth when present
    "extra": "tts",
    "summary": "text-to-speech models: Orpheus (SNAC), Sesame CSM, Llasa (XCodec2), Spark-TTS (BiCodec), OuteTTS (DAC)",
}
