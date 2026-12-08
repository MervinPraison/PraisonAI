"""Speech-to-text fine-tuning (``task: speech``): Whisper and other seq2seq ASR models."""

TASK = {
    "names": ("speech", "speech-to-text", "stt", "asr", "transcription"),
    "trainer": "praisonai_train.train.speech.trainer",
    "needs_unsloth": False,  # transformers + peft; uses unsloth's FastModel when present
    "extra": "audio",
    "summary": "speech-to-text models (Whisper, any AutoModelForSpeechSeq2Seq), WER/CER eval",
}
