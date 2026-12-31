#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This script handles uploading trained vision models to Hugging Face and Ollama.
It reads configuration from config.yaml and provides options to upload in different formats.
"""

import os

from praisonai_train._hub import (
    clean_local_repo_dir, hf_push_errors, hub_push_kwargs, push_gguf, push_merged, push_card,
)
import yaml
import shutil
import subprocess


def _lazy_import_vision_upload_deps():
    """Import heavy vision deps only when needed (mirrors train_vision.py)."""
    try:
        # unsloth first: it patches transformers/peft only when imported first.
        import unsloth  # noqa: F401
        from unsloth import FastVisionModel
        import torch
        globals().update({"torch": torch, "FastVisionModel": FastVisionModel})
    except ImportError as e:
        raise ImportError(
            "Vision upload dependencies missing. "
            "Install with: pip install torch unsloth"
        ) from e

class UploadVisionModel:
    def __init__(self, config_path="config.yaml"):
        _lazy_import_vision_upload_deps()
        self.load_config(config_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.hf_tokenizer = None

    def load_config(self, path):
        """Load configuration from yaml file."""
        with open(path, "r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)
        print("DEBUG: Loaded config with the keys:", ", ".join(map(str, self.config)) if isinstance(self.config, dict) else type(self.config).__name__)

    def prepare_model(self):
        """Load the trained model for uploading."""
        print("DEBUG: Loading trained model and tokenizer...")
        self.model, original_tokenizer = FastVisionModel.from_pretrained(
            # Where train_vision.py saved the adapter: final_model_dir, else the
            # old output_dir key, else the trainer's default folder (the old
            # default "lora_model" is the LLM trainer's folder, never written here).
            model_name=(self.config.get("final_model_dir")
                        or self.config.get("output_dir")
                        or "lora_vision_model"),
            load_in_4bit=self.config.get("load_in_4bit", True)
        )
        self.hf_tokenizer = original_tokenizer
        print("DEBUG: Model and tokenizer loaded successfully.")

    def save_model_merged(self):
        """Save merged model to Hugging Face Hub."""
        print(f"DEBUG: Saving merged model to Hugging Face Hub: {self.config['hf_model_name']}")
        # Guarded: the LLM path has always checked that this is a local
        # directory name and not a Hub repo id. This copy did not, so a bare
        # `hf_model_name` deleted a local directory of the same name.
        clean_local_repo_dir(self.config["hf_model_name"])
        push_merged(self.model, self.hf_tokenizer, self.config["hf_model_name"], self.config,
                    save_method=self.config.get("save_method", "merged_16bit"))
        print("DEBUG: Model saved to Hugging Face Hub successfully.")

    def push_model_gguf(self):
        """Push model in GGUF format to Hugging Face Hub."""
        from praisonai_train.train._export_preflight import normalize_quantization_method
        quant = normalize_quantization_method(
            self.config.get("quantization_method"), default="q4_k_m", resolve_alias=True)
        print(f"DEBUG: Pushing GGUF model to Hugging Face Hub: {self.config['hf_model_name']}")
        push_gguf(self.model, self.hf_tokenizer, self.config["hf_model_name"], self.config,
                  quantization_method=quant)
        print("DEBUG: GGUF model pushed to Hugging Face Hub successfully.")

    def prepare_modelfile_content(self):
        """Ollama Modelfile in the base model's own chat format.

        Shares train_vision.build_vision_modelfile: unsloth's template mapper /
        the processor's own template first, the old Llama-3.2 text only as a
        fallback (it used to be written for every vision model).
        """
        from praisonai_train.train_vision import build_vision_modelfile
        return build_vision_modelfile(
            self.hf_tokenizer, self.config.get("model_name"), self.config["hf_model_name"])

    def create_and_push_ollama_model(self):
        """Create and push model to Ollama."""
        from praisonai_train.train._export_preflight import ollama_create_quantization
        from praisonai_train.train._ollama import create_and_push_ollama_model
        tag = self.config.get('model_parameters', 'latest')
        print(f"DEBUG: Creating Ollama model: {self.config['ollama_model']}:{tag}")
        modelfile_content = self.prepare_modelfile_content()
        quant = ollama_create_quantization(
            self.config.get("quantization_method"),
            modelfile_content=modelfile_content,
        )
        print("DEBUG: Starting Ollama server and creating model...")
        create_and_push_ollama_model(
            self.config['ollama_model'],
            tag,
            modelfile_content,
            quantization=quant,
        )
        print("DEBUG: Model pushed to Ollama successfully.")

    def upload(self, target="all"):
        """
        Upload the model to specified targets.
        Args:
            target (str): One of 'all', 'huggingface', 'huggingface_gguf', or 'ollama'
        """
        self.prepare_model()
        
        if target in ["all", "huggingface"]:
            self.save_model_merged()
        
        if target in ["all", "huggingface_gguf"]:
            self.push_model_gguf()

        if target in ["all", "huggingface", "huggingface_gguf"]:
            push_card(self.config.get("final_model_dir") or self.config.get("output_dir")
                      or "lora_vision_model", self.config["hf_model_name"], self.config)
            
        if target in ["all", "ollama"]:
            self.create_and_push_ollama_model()

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Upload Vision Model to Various Platforms")
    parser.add_argument("--config", default="config.yaml", help="Path to configuration file")
    parser.add_argument(
        "--target", 
        choices=["all", "huggingface", "huggingface_gguf", "ollama"],
        default="all",
        help="Target platform to upload to"
    )
    args = parser.parse_args()

    uploader = UploadVisionModel(config_path=args.config)
    uploader.upload(target=args.target)

if __name__ == "__main__":
    main()
