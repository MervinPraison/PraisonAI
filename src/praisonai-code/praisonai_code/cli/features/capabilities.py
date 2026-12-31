"""
Capabilities CLI Handler

Provides CLI commands for all LiteLLM endpoint capabilities.
"""

import argparse
import re
import sys
from typing import List, Optional, Tuple


def _cap(submodule: str, attr: str):
    """Load a wrapper capabilities symbol (requires pip install praisonai)."""
    from praisonai_code._wrapper_bridge import get_wrapper_attr
    return get_wrapper_attr(f"praisonai.capabilities.{submodule}", attr)


FINE_TUNING_CLOSED_NOTE = (
    "Note: OpenAI closed its self-serve fine-tuning API on December 15, 2026 (HTTP 410). "
    "This command still works with an OpenAI-compatible server that offers fine-tuning. "
    "To train a model yourself, see `praisonai train`."
)


def _print_fine_tuning_error(error: Exception) -> None:
    """Print a fine-tuning error, and explain it when the API is gone (HTTP 410)."""
    print(f"Error: {error}")
    if getattr(error, "status_code", None) == 410 or "Error code: 410" in str(error):
        print(FINE_TUNING_CLOSED_NOTE)


class CapabilitiesHandler:
    """Handler for capabilities CLI commands."""

    # Commands that accept --model.
    MODEL_COMMANDS = frozenset({
        "audio", "embed", "embedding", "images", "moderate", "rerank", "ocr",
        "assistants", "fine-tuning", "completions", "messages", "guardrails",
        "rag", "videos", "responses", "realtime-api",
    })
    
    @staticmethod
    def handle_audio(args, unknown_args):
        """Handle audio subcommands (transcribe, speech)."""
        if not unknown_args:
            print("Usage: praisonai audio <transcribe|speech> [options]")
            print("\nSubcommands:")
            print("  transcribe  Transcribe audio to text")
            print("  speech      Convert text to speech")
            return 1
        
        subcommand = unknown_args[0]
        remaining_args = unknown_args[1:]
        
        if subcommand == "transcribe":
            return CapabilitiesHandler._handle_audio_transcribe(args, remaining_args)
        elif subcommand == "speech":
            return CapabilitiesHandler._handle_audio_speech(args, remaining_args)
        else:
            print(f"Unknown audio subcommand: {subcommand}")
            return 1
    
    @staticmethod
    def _handle_audio_transcribe(args, remaining_args):
        """Handle: praisonai audio transcribe <file> [options]"""
        parser = argparse.ArgumentParser(prog="praisonai audio transcribe")
        parser.add_argument("file", help="Audio file to transcribe")
        parser.add_argument("--model", "-m", default="gpt-transcribe", help="Model to use")
        parser.add_argument("--language", "-l", help="Language code (e.g., en, es)")
        parser.add_argument("--format", "-f", default="text", 
                           choices=["json", "text", "srt", "vtt", "verbose_json"],
                           help="Output format")
        parser.add_argument("--output", "-o", help="Output file path")
        parser.add_argument("--prompt", "-p", help="Prompt to guide transcription")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        transcribe = _cap("audio", "transcribe")
        try:
            result = transcribe(
                audio=parsed.file,
                model=parsed.model,
                language=parsed.language,
                prompt=parsed.prompt,
                response_format=parsed.format,
            )
            
            if parsed.output:
                with open(parsed.output, 'w') as f:
                    f.write(result.text)
                print(f"Transcription saved to: {parsed.output}")
            else:
                print(result.text)
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def _handle_audio_speech(args, remaining_args):
        """Handle: praisonai audio speech <text> [options]"""
        parser = argparse.ArgumentParser(prog="praisonai audio speech")
        parser.add_argument("text", help="Text to convert to speech")
        parser.add_argument("--model", "-m", help="Model to use (default: openai/gpt-audio-1.5)")
        parser.add_argument("--voice", "-v", default="alloy", 
                           choices=["alloy", "echo", "fable", "onyx", "nova", "shimmer"],
                           help="Voice to use")
        parser.add_argument("--format", "-f", default="mp3",
                           choices=["mp3", "opus", "aac", "flac", "wav", "pcm"],
                           help="Output format")
        parser.add_argument("--output", "-o", default="output.mp3", help="Output file path")
        parser.add_argument("--speed", "-s", type=float, default=1.0, help="Speed (0.25-4.0)")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        speech = _cap("audio", "speech")
        try:
            result = speech(
                text=parsed.text,
                **({"model": parsed.model} if parsed.model else {}),
                voice=parsed.voice,
                response_format=parsed.format,
                speed=parsed.speed,
            )
            
            result.save(parsed.output)
            print(f"Audio saved to: {parsed.output}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_images(args, unknown_args):
        """Handle images subcommands."""
        if not unknown_args:
            print("Usage: praisonai images <generate|edit> [options]")
            print("\nSubcommands:")
            print("  generate  Generate images from text")
            print("  edit      Edit an existing image")
            return 1
        
        subcommand = unknown_args[0]
        remaining_args = unknown_args[1:]
        
        if subcommand == "generate":
            return CapabilitiesHandler._handle_images_generate(args, remaining_args)
        elif subcommand == "edit":
            return CapabilitiesHandler._handle_images_edit(args, remaining_args)
        else:
            print(f"Unknown images subcommand: {subcommand}")
            return 1
    
    @staticmethod
    def _handle_images_generate(args, remaining_args):
        """Handle: praisonai images generate <prompt> [options]"""
        parser = argparse.ArgumentParser(prog="praisonai images generate")
        parser.add_argument("prompt", help="Text description of the image")
        parser.add_argument("--model", "-m", default="gpt-image-2.5-flare", help="Model to use")
        parser.add_argument("--size", "-s", default="1024x1024", help="Image size")
        parser.add_argument(
            "--quality",
            "-q",
            default=None,
            choices=["auto", "low", "medium", "high", "standard", "hd"],
            help="Image quality",
        )
        parser.add_argument("--output", "-o", default="output.png", help="Output file path")
        parser.add_argument("--n", type=int, default=1, help="Number of images")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        image_generate = _cap("images", "image_generate")
        try:
            gen_kwargs = {
                "prompt": parsed.prompt,
                "model": parsed.model,
                "size": parsed.size,
                "n": parsed.n,
            }
            if parsed.quality is not None:
                gen_kwargs["quality"] = parsed.quality
            results = image_generate(**gen_kwargs)
            
            for i, result in enumerate(results):
                output_path = parsed.output if len(results) == 1 else f"{parsed.output.rsplit('.', 1)[0]}_{i}.{parsed.output.rsplit('.', 1)[1]}"
                result.save(output_path)
                print(f"Image saved to: {output_path}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def _handle_images_edit(args, remaining_args):
        """Handle: praisonai images edit <image> <prompt> [options]"""
        parser = argparse.ArgumentParser(prog="praisonai images edit")
        parser.add_argument("image", help="Image file to edit")
        parser.add_argument("prompt", help="Edit description")
        parser.add_argument("--model", "-m", help="Model to use (default: gpt-image-2.5-flare)")
        parser.add_argument("--mask", help="Mask image file")
        parser.add_argument("--output", "-o", default="output.png", help="Output file path")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        image_edit = _cap("images", "image_edit")
        try:
            results = image_edit(
                image=parsed.image,
                prompt=parsed.prompt,
                mask=parsed.mask,
                **({"model": parsed.model} if parsed.model else {}),
            )
            
            for i, result in enumerate(results):
                output_path = parsed.output if len(results) == 1 else f"{parsed.output.rsplit('.', 1)[0]}_{i}.{parsed.output.rsplit('.', 1)[1]}"
                result.save(output_path)
                print(f"Image saved to: {output_path}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_files(args, unknown_args):
        """Handle files subcommands."""
        if not unknown_args:
            print("Usage: praisonai files <upload|list|get|delete> [options]")
            print("\nSubcommands:")
            print("  upload   Upload a file")
            print("  list     List uploaded files")
            print("  get      Get file info")
            print("  delete   Delete a file")
            return 1
        
        subcommand = unknown_args[0]
        remaining_args = unknown_args[1:]
        
        if subcommand == "upload":
            return CapabilitiesHandler._handle_files_upload(args, remaining_args)
        elif subcommand == "list":
            return CapabilitiesHandler._handle_files_list(args, remaining_args)
        elif subcommand == "get":
            return CapabilitiesHandler._handle_files_get(args, remaining_args)
        elif subcommand == "delete":
            return CapabilitiesHandler._handle_files_delete(args, remaining_args)
        else:
            print(f"Unknown files subcommand: {subcommand}")
            return 1
    
    @staticmethod
    def _handle_files_upload(args, remaining_args):
        """Handle: praisonai files upload <file> [options]"""
        parser = argparse.ArgumentParser(prog="praisonai files upload")
        parser.add_argument("file", help="File to upload")
        parser.add_argument("--purpose", "-p", default="assistants",
                           choices=["assistants", "batch", "fine-tune"],
                           help="Purpose of the file")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        file_create = _cap("files", "file_create")
        try:
            result = file_create(
                file=parsed.file,
                purpose=parsed.purpose,
            )
            
            print(f"File uploaded: {result.id}")
            print(f"  Filename: {result.filename}")
            print(f"  Purpose: {result.purpose}")
            print(f"  Bytes: {result.bytes}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def _handle_files_list(args, remaining_args):
        """Handle: praisonai files list [options]"""
        parser = argparse.ArgumentParser(prog="praisonai files list")
        parser.add_argument("--purpose", "-p", help="Filter by purpose")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        file_list = _cap("files", "file_list")
        try:
            results = file_list(purpose=parsed.purpose)
            
            if not results:
                print("No files found.")
            else:
                for f in results:
                    print(f"{f.id}: {f.filename} ({f.purpose})")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def _handle_files_get(args, remaining_args):
        """Handle: praisonai files get <file_id>"""
        parser = argparse.ArgumentParser(prog="praisonai files get")
        parser.add_argument("file_id", help="File ID")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        file_retrieve = _cap("files", "file_retrieve")
        try:
            result = file_retrieve(file_id=parsed.file_id)
            
            print(f"File: {result.id}")
            print(f"  Filename: {result.filename}")
            print(f"  Purpose: {result.purpose}")
            print(f"  Bytes: {result.bytes}")
            print(f"  Status: {result.status}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def _handle_files_delete(args, remaining_args):
        """Handle: praisonai files delete <file_id>"""
        parser = argparse.ArgumentParser(prog="praisonai files delete")
        parser.add_argument("file_id", help="File ID")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        file_delete = _cap("files", "file_delete")
        try:
            result = file_delete(file_id=parsed.file_id)
            
            if result:
                print(f"File deleted: {parsed.file_id}")
            else:
                print(f"Failed to delete file: {parsed.file_id}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_embed(args, unknown_args):
        """Handle embed command."""
        parser = argparse.ArgumentParser(prog="praisonai embed")
        parser.add_argument("text", nargs="+", help="Text to embed")
        parser.add_argument("--model", "-m", default="text-embedding-3-small", help="Model to use")
        parser.add_argument("--dimensions", "-d", type=int, help="Output dimensions")
        
        try:
            parsed = parser.parse_args(unknown_args)
        except SystemExit:
            return 1
        
        from praisonaiagents.embedding import embedding
        
        try:
            text_input = " ".join(parsed.text)
            result = embedding(
                input=text_input,
                model=parsed.model,
                dimensions=parsed.dimensions,
            )
            
            print(f"Embeddings generated: {len(result.embeddings)} vectors")
            print(f"Dimensions: {len(result.embeddings[0]) if result.embeddings else 0}")
            if result.usage:
                print(f"Tokens: {result.usage.get('total_tokens', 0)}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_rerank(args, unknown_args):
        """Handle rerank command."""
        parser = argparse.ArgumentParser(prog="praisonai rerank")
        parser.add_argument("query", help="Query to rank against")
        parser.add_argument("--documents", "-d", nargs="+", required=True, help="Documents to rank")
        parser.add_argument("--model", "-m", default="cohere/rerank-english-v3.0", help="Model to use")
        parser.add_argument("--top-n", "-n", type=int, help="Number of top results")
        
        try:
            parsed = parser.parse_args(unknown_args)
        except SystemExit:
            return 1
        rerank = _cap("rerank", "rerank")
        try:
            result = rerank(
                query=parsed.query,
                documents=parsed.documents,
                model=parsed.model,
                top_n=parsed.top_n,
            )
            
            print(f"Ranked {len(result.results)} documents:")
            for r in result.results:
                print(f"  [{r['index']}] Score: {r['relevance_score']:.4f}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_moderate(args, unknown_args):
        """Handle moderate command."""
        parser = argparse.ArgumentParser(prog="praisonai moderate")
        parser.add_argument("text", nargs="+", help="Text to moderate")
        parser.add_argument("--model", "-m", default="omni-moderation-latest", help="Model to use")
        
        try:
            parsed = parser.parse_args(unknown_args)
        except SystemExit:
            return 1
        moderate = _cap("moderations", "moderate")
        try:
            text_input = " ".join(parsed.text)
            results = moderate(
                input=text_input,
                model=parsed.model,
            )
            
            for i, result in enumerate(results):
                print(f"Result {i + 1}:")
                print(f"  Flagged: {result.flagged}")
                if result.flagged:
                    flagged_categories = [k for k, v in result.categories.items() if v]
                    print(f"  Categories: {', '.join(flagged_categories)}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_ocr(args, unknown_args):
        """Handle ocr command."""
        parser = argparse.ArgumentParser(prog="praisonai ocr")
        parser.add_argument("document", help="Document or image to process")
        parser.add_argument("--model", "-m", default="mistral/mistral-ocr-latest", help="Model to use")
        parser.add_argument("--output", "-o", help="Output file path")
        
        try:
            parsed = parser.parse_args(unknown_args)
        except SystemExit:
            return 1
        ocr = _cap("ocr", "ocr")
        try:
            result = ocr(
                document=parsed.document,
                model=parsed.model,
            )
            
            if parsed.output:
                with open(parsed.output, 'w') as f:
                    f.write(result.text)
                print(f"OCR result saved to: {parsed.output}")
            else:
                print(result.text)
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_batches(args, unknown_args):
        """Handle batches subcommands."""
        if not unknown_args:
            print("Usage: praisonai batches <create|list|get|cancel> [options]")
            print("\nSubcommands:")
            print("  create   Create a batch job")
            print("  list     List batch jobs")
            print("  get      Get batch status")
            print("  cancel   Cancel a batch job")
            return 1
        
        subcommand = unknown_args[0]
        remaining_args = unknown_args[1:]
        
        if subcommand == "create":
            return CapabilitiesHandler._handle_batches_create(args, remaining_args)
        elif subcommand == "list":
            return CapabilitiesHandler._handle_batches_list(args, remaining_args)
        elif subcommand == "get":
            return CapabilitiesHandler._handle_batches_get(args, remaining_args)
        elif subcommand == "cancel":
            return CapabilitiesHandler._handle_batches_cancel(args, remaining_args)
        else:
            print(f"Unknown batches subcommand: {subcommand}")
            return 1
    
    @staticmethod
    def _handle_batches_create(args, remaining_args):
        """Handle: praisonai batches create <file_id>"""
        parser = argparse.ArgumentParser(prog="praisonai batches create")
        parser.add_argument("file_id", help="Input file ID")
        parser.add_argument("--endpoint", "-e", default="/v1/chat/completions",
                           choices=["/v1/chat/completions", "/v1/embeddings"])
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        batch_create = _cap("batches", "batch_create")
        try:
            result = batch_create(
                input_file_id=parsed.file_id,
                endpoint=parsed.endpoint,
            )
            
            print(f"Batch created: {result.id}")
            print(f"  Status: {result.status}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def _handle_batches_list(args, remaining_args):
        """Handle: praisonai batches list"""
        parser = argparse.ArgumentParser(prog="praisonai batches list")
        
        try:
            parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        batch_list = _cap("batches", "batch_list")
        try:
            results = batch_list()
            
            if not results:
                print("No batches found.")
            else:
                for b in results:
                    print(f"{b.id}: {b.status} ({b.endpoint})")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def _handle_batches_get(args, remaining_args):
        """Handle: praisonai batches get <batch_id>"""
        parser = argparse.ArgumentParser(prog="praisonai batches get")
        parser.add_argument("batch_id", help="Batch ID")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        batch_retrieve = _cap("batches", "batch_retrieve")
        try:
            result = batch_retrieve(batch_id=parsed.batch_id)
            
            print(f"Batch: {result.id}")
            print(f"  Status: {result.status}")
            print(f"  Endpoint: {result.endpoint}")
            if result.request_counts:
                print(f"  Completed: {result.request_counts.get('completed', 0)}/{result.request_counts.get('total', 0)}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def _handle_batches_cancel(args, remaining_args):
        """Handle: praisonai batches cancel <batch_id>"""
        parser = argparse.ArgumentParser(prog="praisonai batches cancel")
        parser.add_argument("batch_id", help="Batch ID")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        batch_cancel = _cap("batches", "batch_cancel")
        try:
            result = batch_cancel(batch_id=parsed.batch_id)
            
            print(f"Batch cancelled: {result.id}")
            print(f"  Status: {result.status}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_vector_stores(args, unknown_args):
        """Handle vector-stores subcommands."""
        if not unknown_args:
            print("Usage: praisonai vector-stores <create|search> [options]")
            print("\nSubcommands:")
            print("  create   Create a vector store")
            print("  search   Search a vector store")
            return 1
        
        subcommand = unknown_args[0]
        remaining_args = unknown_args[1:]
        
        if subcommand == "create":
            return CapabilitiesHandler._handle_vector_stores_create(args, remaining_args)
        elif subcommand == "search":
            return CapabilitiesHandler._handle_vector_stores_search(args, remaining_args)
        else:
            print(f"Unknown vector-stores subcommand: {subcommand}")
            return 1
    
    @staticmethod
    def _handle_vector_stores_create(args, remaining_args):
        """Handle: praisonai vector-stores create <name>"""
        parser = argparse.ArgumentParser(prog="praisonai vector-stores create")
        parser.add_argument("name", help="Vector store name")
        parser.add_argument("--file-ids", "-f", nargs="+", help="File IDs to add")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        vector_store_create = _cap("vector_stores", "vector_store_create")
        try:
            result = vector_store_create(
                name=parsed.name,
                file_ids=parsed.file_ids,
            )
            
            print(f"Vector store created: {result.id}")
            print(f"  Name: {result.name}")
            print(f"  Status: {result.status}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def _handle_vector_stores_search(args, remaining_args):
        """Handle: praisonai vector-stores search <store_id> <query>"""
        parser = argparse.ArgumentParser(prog="praisonai vector-stores search")
        parser.add_argument("store_id", help="Vector store ID")
        parser.add_argument("query", help="Search query")
        parser.add_argument("--max-results", "-n", type=int, default=10, help="Max results")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        vector_store_search = _cap("vector_stores", "vector_store_search")
        try:
            result = vector_store_search(
                vector_store_id=parsed.store_id,
                query=parsed.query,
                max_num_results=parsed.max_results,
            )
            
            print(f"Search results for: {result.query}")
            for i, r in enumerate(result.results):
                print(f"  [{i + 1}] Score: {r.get('score', 0):.4f}")
                if 'content' in r:
                    for c in r['content'][:1]:  # Show first content
                        text = c.get('text', '')[:100]
                        print(f"      {text}...")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_assistants(args, unknown_args):
        """Handle assistants subcommands."""
        if not unknown_args:
            print("Usage: praisonai assistants <create|list> [options]")
            print("\nSubcommands:")
            print("  create   Create an assistant")
            print("  list     List assistants")
            return 1
        
        subcommand = unknown_args[0]
        remaining_args = unknown_args[1:]
        
        if subcommand == "create":
            return CapabilitiesHandler._handle_assistants_create(args, remaining_args)
        elif subcommand == "list":
            return CapabilitiesHandler._handle_assistants_list(args, remaining_args)
        else:
            print(f"Unknown assistants subcommand: {subcommand}")
            return 1
    
    @staticmethod
    def _handle_assistants_create(args, remaining_args):
        """Handle: praisonai assistants create [options]"""
        parser = argparse.ArgumentParser(prog="praisonai assistants create")
        parser.add_argument("--name", "-n", required=True, help="Assistant name")
        parser.add_argument("--instructions", "-i", help="System instructions")
        parser.add_argument("--model", "-m", default="gpt-6-luna", help="Model to use")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        assistant_create = _cap("assistants", "assistant_create")
        try:
            result = assistant_create(
                name=parsed.name,
                instructions=parsed.instructions,
                model=parsed.model,
            )
            
            print(f"Assistant created: {result.id}")
            print(f"  Name: {result.name}")
            print(f"  Model: {result.model}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def _handle_assistants_list(args, remaining_args):
        """Handle: praisonai assistants list"""
        parser = argparse.ArgumentParser(prog="praisonai assistants list")
        
        try:
            parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        assistant_list = _cap("assistants", "assistant_list")
        try:
            results = assistant_list()
            
            if not results:
                print("No assistants found.")
            else:
                for a in results:
                    print(f"{a.id}: {a.name} ({a.model})")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_fine_tuning(args, unknown_args):
        """Handle fine-tuning subcommands."""
        if not unknown_args:
            print("Usage: praisonai fine-tuning <create|list> [options]")
            print("\nSubcommands:")
            print("  create   Create a fine-tuning job")
            print("  list     List fine-tuning jobs")
            print(f"\n{FINE_TUNING_CLOSED_NOTE}")
            return 1
        
        subcommand = unknown_args[0]
        remaining_args = unknown_args[1:]
        
        if subcommand == "create":
            return CapabilitiesHandler._handle_fine_tuning_create(args, remaining_args)
        elif subcommand == "list":
            return CapabilitiesHandler._handle_fine_tuning_list(args, remaining_args)
        else:
            print(f"Unknown fine-tuning subcommand: {subcommand}")
            return 1
    
    @staticmethod
    def _handle_fine_tuning_create(args, remaining_args):
        """Handle: praisonai fine-tuning create <file_id>"""
        parser = argparse.ArgumentParser(prog="praisonai fine-tuning create")
        parser.add_argument("file_id", help="Training file ID")
        parser.add_argument("--model", "-m", default="gpt-4o-mini-2024-07-18", help="Base model your provider can fine-tune")
        parser.add_argument("--suffix", "-s", help="Model name suffix")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        fine_tuning_create = _cap("fine_tuning", "fine_tuning_create")
        try:
            result = fine_tuning_create(
                training_file=parsed.file_id,
                model=parsed.model,
                suffix=parsed.suffix,
            )
            
            print(f"Fine-tuning job created: {result.id}")
            print(f"  Status: {result.status}")
            print(f"  Model: {result.model}")
            
            return 0
        except Exception as e:
            _print_fine_tuning_error(e)
            return 1
    
    @staticmethod
    def _handle_fine_tuning_list(args, remaining_args):
        """Handle: praisonai fine-tuning list"""
        parser = argparse.ArgumentParser(prog="praisonai fine-tuning list")
        
        try:
            parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        fine_tuning_list = _cap("fine_tuning", "fine_tuning_list")
        try:
            results = fine_tuning_list()
            
            if not results:
                print("No fine-tuning jobs found.")
            else:
                for j in results:
                    print(f"{j.id}: {j.status} ({j.model})")
            
            return 0
        except Exception as e:
            _print_fine_tuning_error(e)
            return 1
    
    @staticmethod
    def handle_completions(args, unknown_args):
        """Handle completions subcommands."""
        parser = argparse.ArgumentParser(prog="praisonai completions")
        parser.add_argument("prompt", nargs="?", help="Prompt text")
        parser.add_argument("--model", "-m", default="gpt-6-luna", help="Model to use")
        parser.add_argument("--max-tokens", type=int, help="Maximum tokens")
        parser.add_argument("--temperature", "-t", type=float, default=1.0, help="Temperature")
        parser.add_argument("--system", "-s", help="System prompt")
        
        try:
            parsed = parser.parse_args(unknown_args)
        except SystemExit:
            return 1
        
        if not parsed.prompt:
            print("Usage: praisonai completions <prompt> [options]")
            return 1
        chat_completion = _cap("completions", "chat_completion")
        try:
            messages = []
            if parsed.system:
                messages.append({"role": "system", "content": parsed.system})
            messages.append({"role": "user", "content": parsed.prompt})
            
            result = chat_completion(
                messages=messages,
                model=parsed.model,
                temperature=parsed.temperature,
                max_tokens=parsed.max_tokens,
            )
            
            print(result.content)
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_messages(args, unknown_args):
        """Handle messages subcommands."""
        if not unknown_args:
            print("Usage: praisonai messages <create|count-tokens> [options]")
            return 1
        
        subcommand = unknown_args[0]
        remaining_args = unknown_args[1:]
        
        if subcommand == "create":
            return CapabilitiesHandler._handle_messages_create(args, remaining_args)
        elif subcommand == "count-tokens":
            return CapabilitiesHandler._handle_count_tokens(args, remaining_args)
        else:
            print(f"Unknown messages subcommand: {subcommand}")
            return 1
    
    @staticmethod
    def _handle_messages_create(args, remaining_args):
        """Handle: praisonai messages create <prompt>"""
        parser = argparse.ArgumentParser(prog="praisonai messages create")
        parser.add_argument("prompt", help="Prompt text")
        parser.add_argument("--model", "-m", default="gpt-6-luna", help="Model")
        parser.add_argument("--max-tokens", type=int, default=1024, help="Max tokens")
        parser.add_argument("--system", "-s", help="System prompt")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        messages_create = _cap("messages", "messages_create")
        try:
            result = messages_create(
                messages=[{"role": "user", "content": parsed.prompt}],
                model=parsed.model,
                max_tokens=parsed.max_tokens,
                system=parsed.system,
            )
            
            if result.content:
                for block in result.content:
                    if block.get("type") == "text":
                        print(block.get("text", ""))
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def _handle_count_tokens(args, remaining_args):
        """Handle: praisonai messages count-tokens <text>"""
        parser = argparse.ArgumentParser(prog="praisonai messages count-tokens")
        parser.add_argument("text", help="Text to count tokens for")
        parser.add_argument("--model", "-m", default="gpt-6-luna", help="Model for tokenization")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        count_tokens = _cap("messages", "count_tokens")
        try:
            result = count_tokens(
                messages=[{"role": "user", "content": parsed.text}],
                model=parsed.model,
            )
            
            print(f"Token count: {result.input_tokens}")
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_guardrails(args, unknown_args):
        """Handle guardrails subcommands."""
        parser = argparse.ArgumentParser(prog="praisonai guardrails")
        parser.add_argument("content", help="Content to check")
        parser.add_argument("--rules", "-r", nargs="+", help="Rules to apply")
        parser.add_argument("--model", "-m", default="gpt-6-luna", help="Model to use")
        
        try:
            parsed = parser.parse_args(unknown_args)
        except SystemExit:
            return 1
        apply_guardrail = _cap("guardrails", "apply_guardrail")
        try:
            result = apply_guardrail(
                content=parsed.content,
                rules=parsed.rules,
                model=parsed.model,
            )
            
            if result.passed:
                print("Content passed guardrail check")
            else:
                print("Content failed guardrail check")
                if result.violations:
                    for v in result.violations:
                        print(f"  - {v}")
            
            return 0 if result.passed else 1
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_rag(args, unknown_args):
        """Handle RAG subcommands."""
        parser = argparse.ArgumentParser(prog="praisonai rag")
        parser.add_argument("query", help="Query string")
        parser.add_argument("--documents", "-d", nargs="+", help="Documents to search")
        parser.add_argument("--vector-store", "-v", help="Vector store ID")
        parser.add_argument("--model", "-m", default="gpt-6-luna", help="Model to use")
        
        try:
            parsed = parser.parse_args(unknown_args)
        except SystemExit:
            return 1
        rag_query = _cap("rag", "rag_query")
        try:
            result = rag_query(
                query=parsed.query,
                documents=parsed.documents,
                vector_store_id=parsed.vector_store,
                model=parsed.model,
            )
            
            print(result.answer)
            
            if result.sources:
                print("\nSources:")
                for s in result.sources[:3]:
                    print(f"  - {s.get('text', '')[:100]}...")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_realtime(args, unknown_args):
        """Handle realtime subcommands."""
        parser = argparse.ArgumentParser(prog="praisonai realtime")
        parser.add_argument("action", choices=["connect", "info"], help="Action")
        parser.add_argument("--model", "-m", default="gpt-realtime-2.1", help="Model")
        
        try:
            parsed = parser.parse_args(unknown_args)
        except SystemExit:
            return 1
        realtime_connect = _cap("realtime", "realtime_connect")
        try:
            if parsed.action == "connect":
                session = realtime_connect(model=parsed.model)
                print(f"Session ID: {session.id}")
                print(f"URL: {session.url}")
                print(f"Status: {session.status}")
            else:
                print("Realtime API info:")
                print("  - Supports audio/text modalities")
                print("  - Use WebSocket connection for streaming")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_videos(args, unknown_args):
        """Handle video generation."""
        parser = argparse.ArgumentParser(prog="praisonai videos")
        parser.add_argument("prompt", nargs="?", help="Video description")
        parser.add_argument("--id", help="Save a video that was made before, needs --output. Nothing new is made")
        default_model = "vertex_ai/veo-3.1-fast-generate-001"
        parser.add_argument("--model", "-m", help=f"Model to use (default: {default_model}, 4 seconds)")
        parser.add_argument("--output", "-o", help="Wait for the video and save it to this file")
        
        try:
            parsed = parser.parse_args(unknown_args)
            if bool(parsed.prompt) == bool(parsed.id):
                parser.error("give either a video description or --id")
            if parsed.id == "":
                parser.error("--id is empty")
            if parsed.id and not parsed.output:
                parser.error("--id needs --output")
        except SystemExit:
            return 1
        if parsed.output:
            # A named model keeps its provider's own length.
            return CapabilitiesHandler._save_video(
                parsed.prompt, parsed.model or default_model, None if parsed.model else "4", parsed.output,
                video_id=parsed.id,
            )
        video_generate = _cap("videos", "video_generate")
        try:
            result = video_generate(
                prompt=parsed.prompt,
                model=parsed.model or default_model,
                # A named model keeps its provider's own length.
                duration=None if parsed.model else 4,
            )
            
            print(f"Video ID: {result.id}")
            if result.url:
                print(f"URL: {result.url}")
            elif result.id:
                print("No file was saved. To wait for this video and save it, run:")
                print("  " + CapabilitiesHandler._save_video_command(
                    result.id, parsed.model or default_model, "video.mp4"))
            print(f"Status: {result.status}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def _save_video_command(video_id, model, output):
        """The command line that saves a video which was already made and paid for."""
        import shlex

        return shlex.join(["praisonai", "videos", "--id", str(video_id), "--model", model, f"--output={output}"])
    
    @staticmethod
    def _save_video(prompt, model, seconds, output, video_id=None):
        """Wait until a video is ready and write it to ``output``.

        Makes a new video from ``prompt``, unless ``video_id`` names one.
        """
        import os

        folder = os.path.dirname(os.path.abspath(output))
        target = output if os.path.exists(output) else folder
        if os.path.isdir(output) or not os.access(target, os.W_OK):
            # Checked first: the provider bills the video before it can be saved.
            print(f"Error: cannot write to {output}")
            return 1
        try:
            from praisonaiagents import VideoAgent, VideoConfig
            agent = VideoAgent(llm=model, video=VideoConfig(seconds=seconds), verbose=False)
            if not video_id:
                video_id = agent.generate(prompt).id
                print(f"Video ID: {video_id}")
            video = agent.wait_for_completion(video_id)
            if video.status != "completed":
                print(f"Error: the video ended with status {video.status}: {getattr(video, 'error', None)}")
                return 1
            print(f"Video saved to: {agent.download(video_id, output)}")
            return 0
        except (Exception, KeyboardInterrupt) as e:
            stopped = isinstance(e, KeyboardInterrupt)
            print("Stopped waiting." if stopped else f"Error: {e}")
            if video_id:
                # The provider keeps the video, and it is billed already.
                print("To fetch this video without making a new one, run:")
                print("  " + CapabilitiesHandler._save_video_command(video_id, model, output))
            return 130 if stopped else 1
    
    @staticmethod
    def handle_a2a(args, unknown_args):
        """Handle agent-to-agent communication."""
        parser = argparse.ArgumentParser(prog="praisonai a2a")
        parser.add_argument("message", help="Message to send")
        parser.add_argument("--target", "-t", required=True, help="Target agent name")
        
        try:
            parsed = parser.parse_args(unknown_args)
        except SystemExit:
            return 1
        a2a_send = _cap("a2a", "a2a_send")
        try:
            result = a2a_send(
                message=parsed.message,
                target_agent=parsed.target,
            )
            
            print(f"Message ID: {result.id}")
            print(f"Status: {result.status}")
            if result.response:
                print(f"Response: {result.response}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_containers(args, unknown_args):
        """Handle container operations."""
        if not unknown_args:
            print("Usage: praisonai containers <create|files> [options]")
            return 1
        
        subcommand = unknown_args[0]
        remaining_args = unknown_args[1:]
        
        if subcommand == "create":
            return CapabilitiesHandler._handle_container_create(args, remaining_args)
        elif subcommand == "files":
            return CapabilitiesHandler._handle_container_files(args, remaining_args)
        else:
            print(f"Unknown containers subcommand: {subcommand}")
            return 1
    
    @staticmethod
    def _handle_container_create(args, remaining_args):
        """Handle: praisonai containers create"""
        parser = argparse.ArgumentParser(prog="praisonai containers create")
        parser.add_argument("--image", "-i", default="python:3.11", help="Container image")
        parser.add_argument("--name", "-n", help="Container name")
        
        try:
            parsed = parser.parse_args(remaining_args)
        except SystemExit:
            return 1
        container_create = _cap("containers", "container_create")
        try:
            result = container_create(
                image=parsed.image,
                name=parsed.name,
            )
            
            print(f"Container ID: {result.id}")
            print(f"Status: {result.status}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def _handle_container_files(args, remaining_args):
        """Handle: praisonai containers files <action>"""
        if not remaining_args or remaining_args[0] in ("--help", "-h"):
            print("Usage: praisonai containers files <read|write|list> [options]")
            return 1
        
        action = remaining_args[0]
        action_args = remaining_args[1:]
        
        if action == "read":
            parser = argparse.ArgumentParser(prog="praisonai containers files read")
            parser.add_argument("container_id", help="Container ID")
            parser.add_argument("path", help="File path")
            
            try:
                parsed = parser.parse_args(action_args)
            except SystemExit:
                return 1
            container_file_read = _cap("container_files", "container_file_read")
            try:
                result = container_file_read(
                    container_id=parsed.container_id,
                    path=parsed.path,
                )
                
                if result.content:
                    print(result.content)
                else:
                    print("(empty or not available)")
                
                return 0
            except Exception as e:
                print(f"Error: {e}")
                return 1
        
        elif action == "list":
            parser = argparse.ArgumentParser(prog="praisonai containers files list")
            parser.add_argument("container_id", help="Container ID")
            parser.add_argument("--path", "-p", default="/", help="Directory path")
            
            try:
                parsed = parser.parse_args(action_args)
            except SystemExit:
                return 1
            container_file_list = _cap("container_files", "container_file_list")
            try:
                results = container_file_list(
                    container_id=parsed.container_id,
                    path=parsed.path,
                )
                
                if not results:
                    print("No files found.")
                else:
                    for f in results:
                        print(f.path)
                
                return 0
            except Exception as e:
                print(f"Error: {e}")
                return 1
        
        else:
            print(f"Unknown action: {action}")
            return 1
    
    @staticmethod
    def handle_passthrough(args, unknown_args):
        """Handle passthrough API calls."""
        parser = argparse.ArgumentParser(prog="praisonai passthrough")
        parser.add_argument("provider", help="Provider name")
        parser.add_argument("endpoint", help="API endpoint")
        parser.add_argument("--method", "-X", default="POST", help="HTTP method")
        parser.add_argument("--data", "-d", help="JSON data")
        
        try:
            parsed = parser.parse_args(unknown_args)
        except SystemExit:
            return 1
        passthrough = _cap("passthrough", "passthrough")
        import json
        
        try:
            data = json.loads(parsed.data) if parsed.data else None
            
            result = passthrough(
                provider=parsed.provider,
                endpoint=parsed.endpoint,
                method=parsed.method,
                data=data,
            )
            
            print(f"Status: {result.status_code}")
            if result.data:
                print(json.dumps(result.data, indent=2))
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_responses(args, unknown_args):
        """Handle responses API."""
        parser = argparse.ArgumentParser(prog="praisonai responses")
        parser.add_argument("input", help="Input text")
        parser.add_argument("--model", "-m", default="gpt-6-luna", help="Model")
        parser.add_argument("--instructions", "-i", help="Instructions")
        
        try:
            parsed = parser.parse_args(unknown_args)
        except SystemExit:
            return 1
        responses_create = _cap("responses", "responses_create")
        try:
            result = responses_create(
                input=parsed.input,
                model=parsed.model,
                instructions=parsed.instructions,
            )
            
            print(result.output or "(no output)")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1
    
    @staticmethod
    def handle_search(args, unknown_args):
        """Handle search operations.

        By default this performs an OpenAI-style web search. If knowledge-base
        retrieval flags (``--collection``/``-c``, ``--top-k``/``-k`` or
        ``--hybrid``) are supplied, the command is delegated to the Typer
        retrieval CLI (``retrieval.search_command``) so that RAG queries work
        from the top-level ``praisonai search`` command.
        """
        retrieval_flags = {"--collection", "-c", "--top-k", "-k", "--hybrid"}
        if any(arg.split("=", 1)[0] in retrieval_flags for arg in unknown_args):
            try:
                from ..commands.retrieval import register_commands
                import typer as _typer
            except ImportError as e:
                print(f"ERROR: {e}")
                return 1

            retrieval_app = _typer.Typer()
            register_commands(retrieval_app)
            try:
                retrieval_app(["search", *list(unknown_args)], standalone_mode=False)
            except SystemExit as e:
                return e.code if e.code else 0
            except _typer.Exit as e:
                return e.exit_code if e.exit_code else 0
            except Exception as e:
                print(f"Error: {e}")
                return 1
            return 0

        parser = argparse.ArgumentParser(prog="praisonai search")
        parser.add_argument("query", help="Search query")
        parser.add_argument("--max-results", "-n", type=int, default=5, help="Max results")
        
        try:
            parsed = parser.parse_args(unknown_args)
        except SystemExit:
            return 1
        search = _cap("search", "search")
        try:
            result = search(
                query=parsed.query,
                max_results=parsed.max_results,
            )
            
            if not result.results:
                print("No results found.")
            else:
                for r in result.results:
                    title = r.get("title", "Untitled")
                    url = r.get("url", "")
                    print(f"- {title}")
                    if url:
                        print(f"  {url}")
            
            return 0
        except Exception as e:
            print(f"Error: {e}")
            return 1


# Verb -> CapabilitiesHandler method. Each method parses its own options.
CAPABILITY_HANDLERS = {
    'audio': 'handle_audio',
    'embed': 'handle_embed',
    'embedding': 'handle_embed',  # Alias for embed
    'images': 'handle_images',
    'moderate': 'handle_moderate',
    'files': 'handle_files',
    'batches': 'handle_batches',
    'vector-stores': 'handle_vector_stores',
    'rerank': 'handle_rerank',
    'ocr': 'handle_ocr',
    'assistants': 'handle_assistants',
    'fine-tuning': 'handle_fine_tuning',
    'completions': 'handle_completions',
    'messages': 'handle_messages',
    'guardrails': 'handle_guardrails',
    'rag': 'handle_rag',
    'videos': 'handle_videos',
    'a2a': 'handle_a2a',
    'containers': 'handle_containers',
    'passthrough': 'handle_passthrough',
    'responses': 'handle_responses',
    'search': 'handle_search',
    'realtime-api': 'handle_realtime',
}

# Verbs that take a subcommand and print their usage when called without one.
_SUBCOMMAND_VERBS = frozenset({
    'audio', 'images', 'files', 'batches', 'vector-stores', 'assistants',
    'fine-tuning', 'messages', 'containers',
})


def split_capability(argv: List[str]) -> Optional[Tuple[str, List[str]]]:
    """Return the capability verb of a command line and what follows it.

    Display switches may stand before the verb (``--quiet videos ...``). With
    anything else in front, or another command, the answer is ``None``.
    """
    for at, token in enumerate(argv):
        if token in CAPABILITY_HANDLERS:
            return token, argv[at + 1:]
        if not re.fullmatch(r"--verbose|--quiet|-[vq]+", token):
            break
    return None


def run_capability(command: str, argv: List[str]) -> int:
    """Run a capability verb with everything that followed it on the command line.

    ``argv`` must not have been through the shared legacy parser: that parser
    owns options with the same names (``--model``, ``--output``, ``--help``) and
    takes them away from the verb.
    """
    # Display switches of the main parser that scripts may pass. Only ``images``
    # has an option of the same name: ``-q`` is its --quality.
    switches = {"--verbose", "--quiet"}
    if command != "images":
        switches.add("-q")
    verb = next((token for token in argv if not token.startswith("-")), None)
    if command != "rag" and (command, verb) != ("audio", "speech"):  # -v is --vector-store, --voice
        switches.add("-v")
    # Everything after "--" is text for the verb, also when it looks like an option.
    end = argv.index("--") if "--" in argv else len(argv)
    options = [token for token in argv[:end]
               if token not in switches and not re.fullmatch(r"-[vq]{2,}", token)]
    if command in _SUBCOMMAND_VERBS:
        while options and options[0] in ("-v", "-q"):  # before the subcommand they are always display switches
            options.pop(0)
    if command == "images":  # a -q without a value is --quiet, not --quality
        options = [token for at, token in enumerate(options)
                   if token != "-q" or (options[at + 1:] and not options[at + 1].startswith("-"))]
    argv = options + argv[end:]
    wants_help = "--help" in options or "-h" in options
    if command in _SUBCOMMAND_VERBS and argv[:1] in (["--help"], ["-h"]):
        argv = []
    code = getattr(CapabilitiesHandler, CAPABILITY_HANDLERS[command])(None, argv)
    return 0 if wants_help else (code or 0)
