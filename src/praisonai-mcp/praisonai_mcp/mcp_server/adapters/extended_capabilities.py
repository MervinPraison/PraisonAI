"""
Extended Capabilities Adapter

Maps additional PraisonAI capabilities to MCP tools:
- Videos
- Files
- Batches
- Vector Stores
- OCR
- Assistants
- Fine-tuning
- A2A
- Containers
- Skills
- Realtime
"""

import functools
import logging
from typing import List, Optional

from ..registry import register_tool
from .capabilities import _cap

logger = logging.getLogger(__name__)


def _local_path(path: str) -> str:
    """Resolve a caller-supplied server path inside the working directory."""
    from praisonaiagents.tools.path_safety import resolve_within_root

    safe = resolve_within_root(path)
    if safe is None:
        raise ValueError(f"path must be inside the working directory: {path}")
    return safe


def _guard(what: str):
    """Return a tool's failure as an ``Error: ...`` text; ``what`` names a missing import."""
    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except ImportError:
                return f"Error: {what} not available"
            except Exception as e:
                if e.__traceback__.tb_next is None:  # wrong arguments, the tool never ran
                    raise
                return f"Error: {e}"
        return wrapper
    return decorate


def register_extended_capability_tools() -> None:
    """Register extended capability-based MCP tools."""
    
    # Video tools
    @register_tool("praisonai.videos.generate")
    def videos_generate(
        prompt: str,
        model: Optional[str] = None,
        duration: Optional[int] = None,
    ) -> str:
        """Generate video from text prompt.

        :param model: Default: vertex_ai/veo-3.1-fast-generate-001
        :param duration: Length in seconds. Default: 4 without a model, the provider's own length with one
        """
        try:
            video_generate = _cap("video_generate")
        except ImportError:
            return "Error: Video generation not available"
        try:
            result = video_generate(prompt=prompt, model=model, duration=duration)
            return str(result)
        except Exception as e:
            return f"Error: {e}"
    
    # File tools
    @register_tool("praisonai.files.create")
    @_guard("File operations")
    def files_create(
        file_path: str,
        purpose: str = "assistants",
    ) -> str:
        """Upload a file."""
        file_create = _cap("file_create")
        result = file_create(file=_local_path(file_path), purpose=purpose)
        if hasattr(result, "id"):
            return f"File created: {result.id}"
        return str(result)
    
    @register_tool("praisonai.files.list")
    @_guard("File operations")
    def files_list(purpose: Optional[str] = None) -> str:
        """List uploaded files."""
        file_list = _cap("file_list")
        result = file_list(purpose=purpose)
        if hasattr(result, "data"):
            files = [{"id": f.id, "filename": f.filename} for f in result.data]
            return str(files)
        return str(result)
    
    @register_tool("praisonai.files.retrieve")
    @_guard("File operations")
    def files_retrieve(file_id: str) -> str:
        """Retrieve file metadata."""
        file_retrieve = _cap("file_retrieve")
        result = file_retrieve(file_id=file_id)
        return str(result)
    
    @register_tool("praisonai.files.delete")
    @_guard("File operations")
    def files_delete(file_id: str) -> str:
        """Delete a file."""
        file_delete = _cap("file_delete")
        file_delete(file_id=file_id)
        return f"File deleted: {file_id}"
    
    @register_tool("praisonai.files.content")
    @_guard("File operations")
    def files_content(file_id: str) -> str:
        """Get file content."""
        file_content = _cap("file_content")
        result = file_content(file_id=file_id)
        return str(result)
    
    # Batch tools
    @register_tool("praisonai.batches.create")
    @_guard("Batch operations")
    def batches_create(
        input_file_id: str,
        endpoint: str = "/v1/chat/completions",
        completion_window: str = "24h",
    ) -> str:
        """Create a batch processing job."""
        batch_create = _cap("batch_create")
        result = batch_create(
            input_file_id=input_file_id,
            endpoint=endpoint,
            completion_window=completion_window,
        )
        if hasattr(result, "id"):
            return f"Batch created: {result.id}"
        return str(result)
    
    @register_tool("praisonai.batches.list")
    @_guard("Batch operations")
    def batches_list() -> str:
        """List batch jobs."""
        batch_list = _cap("batch_list")
        result = batch_list()
        return str(result)
    
    @register_tool("praisonai.batches.retrieve")
    @_guard("Batch operations")
    def batches_retrieve(batch_id: str) -> str:
        """Retrieve batch job status."""
        batch_retrieve = _cap("batch_retrieve")
        result = batch_retrieve(batch_id=batch_id)
        return str(result)
    
    @register_tool("praisonai.batches.cancel")
    @_guard("Batch operations")
    def batches_cancel(batch_id: str) -> str:
        """Cancel a batch job."""
        batch_cancel = _cap("batch_cancel")
        batch_cancel(batch_id=batch_id)
        return f"Batch cancelled: {batch_id}"
    
    # Vector Store tools
    @register_tool("praisonai.vector_stores.create")
    @_guard("Vector store operations")
    def vector_stores_create(
        name: str,
        file_ids: Optional[List[str]] = None,
    ) -> str:
        """Create a vector store."""
        vector_store_create = _cap("vector_store_create")
        result = vector_store_create(name=name, file_ids=file_ids or [])
        if hasattr(result, "id"):
            return f"Vector store created: {result.id}"
        return str(result)
    
    @register_tool("praisonai.vector_stores.search")
    @_guard("Vector store operations")
    def vector_stores_search(
        vector_store_id: str,
        query: str,
        max_results: int = 10,
    ) -> str:
        """Search a vector store."""
        vector_store_search = _cap("vector_store_search")
        result = vector_store_search(
            vector_store_id=vector_store_id,
            query=query,
            max_num_results=max_results,
        )
        return str(result)
    
    @register_tool("praisonai.vector_stores.file_create")
    @_guard("Vector store operations")
    def vector_stores_file_create(
        vector_store_id: str,
        file_id: str,
    ) -> str:
        """Add a file to a vector store."""
        vector_store_file_create = _cap("vector_store_file_create")
        vector_store_file_create(
            vector_store_id=vector_store_id,
            file_id=file_id,
        )
        return f"File {file_id} added to vector store {vector_store_id}"
    
    @register_tool("praisonai.vector_stores.file_list")
    @_guard("Vector store operations")
    def vector_stores_file_list(vector_store_id: str) -> str:
        """List files in a vector store."""
        vector_store_file_list = _cap("vector_store_file_list")
        result = vector_store_file_list(vector_store_id=vector_store_id)
        return str(result)
    
    # OCR tools
    @register_tool("praisonai.ocr")
    @_guard("OCR")
    def ocr_extract(
        image_path: str,
        model: str = "mistral/mistral-ocr-latest",
    ) -> str:
        """Extract text from image using OCR."""
        ocr = _cap("ocr")
        if not image_path.startswith(("http://", "https://", "data:")):
            image_path = _local_path(image_path)
        result = ocr(document=image_path, model=model)
        return str(result)
    
    # Assistant tools
    @register_tool("praisonai.assistants.create")
    @_guard("Assistants")
    def assistants_create(
        name: str,
        instructions: str,
        model: str = "gpt-6-luna",
        tools: Optional[List[str]] = None,
    ) -> str:
        """Create an OpenAI-style assistant.

        OpenAI shut its Assistants API down on Aug 26, 2026; this needs another
        server that still offers it.
        """
        assistant_create = _cap("assistant_create")
        result = assistant_create(
            name=name,
            instructions=instructions,
            model=model,
            tools=tools or [],
        )
        if hasattr(result, "id"):
            return f"Assistant created: {result.id}"
        return str(result)
    
    @register_tool("praisonai.assistants.list")
    @_guard("Assistants")
    def assistants_list() -> str:
        """List assistants."""
        assistant_list = _cap("assistant_list")
        result = assistant_list()
        return str(result)
    
    # Fine-tuning tools
    @register_tool("praisonai.fine_tuning.create")
    @_guard("Fine-tuning")
    def fine_tuning_create(
        training_file: str,
        model: str = "gpt-4o-mini-2024-07-18",
        suffix: Optional[str] = None,
    ) -> str:
        """Create a fine-tuning job.

        OpenAI shut its self-serve fine-tuning API down on Dec 15, 2026; this
        needs another server that still offers it, and a base model it can train.
        """
        fine_tuning_create = _cap("fine_tuning_create")
        result = fine_tuning_create(
            training_file=training_file,
            model=model,
            suffix=suffix,
        )
        if hasattr(result, "id"):
            return f"Fine-tuning job created: {result.id}"
        return str(result)
    
    @register_tool("praisonai.fine_tuning.list")
    @_guard("Fine-tuning")
    def fine_tuning_list() -> str:
        """List fine-tuning jobs."""
        fine_tuning_list = _cap("fine_tuning_list")
        result = fine_tuning_list()
        return str(result)
    
    # A2A tools
    @register_tool("praisonai.a2a.send")
    @_guard("A2A")
    def a2a_send(
        agent_url: str,
        message: str,
        task_id: Optional[str] = None,
    ) -> str:
        """Send message to another agent via A2A protocol."""
        a2a_send = _cap("a2a_send")
        extra = {"task_id": task_id} if task_id is not None else {}
        result = a2a_send(
            target_agent=agent_url,
            message=message,
            **extra,
        )
        return str(result)
    
    # Container tools
    @register_tool("praisonai.containers.create")
    @_guard("Containers")
    def containers_create(
        name: str,
        image: str = "python:3.11",
    ) -> str:
        """Create a container for code execution."""
        container_create = _cap("container_create")
        result = container_create(name=name, image=image)
        if hasattr(result, "id"):
            return f"Container created: {result.id}"
        return str(result)
    
    @register_tool("praisonai.containers.file_read")
    @_guard("Containers")
    def containers_file_read(
        container_id: str,
        file_path: str,
    ) -> str:
        """Read a file from a container."""
        container_file_read = _cap("container_file_read")
        result = container_file_read(
            container_id=container_id,
            path=file_path,
        )
        return str(result)
    
    @register_tool("praisonai.containers.file_write")
    @_guard("Containers")
    def containers_file_write(
        container_id: str,
        file_path: str,
        content: str,
    ) -> str:
        """Write a file to a container."""
        container_file_write = _cap("container_file_write")
        container_file_write(
            container_id=container_id,
            path=file_path,
            content=content,
        )
        return f"File {file_path} written to container {container_id}"
    
    # Skills tools
    @register_tool("praisonai.skills.list")
    @_guard("Skills")
    def skills_list() -> str:
        """List available skills."""
        skill_list = _cap("skill_list")
        result = skill_list()
        return str(result)
    
    @register_tool("praisonai.skills.load")
    @_guard("Skills")
    def skills_load(skill_path: str) -> str:
        """Load a skill from path."""
        skill_load = _cap("skill_load")
        result = skill_load(skill_name=skill_path)
        return str(result)
    
    # Realtime tools
    @register_tool("praisonai.realtime.connect")
    @_guard("Realtime")
    def realtime_connect(
        model: str = "gpt-realtime-2.1",
    ) -> str:
        """Connect to realtime API."""
        realtime_connect = _cap("realtime_connect")
        result = realtime_connect(model=model)
        return str(result)
    
    @register_tool("praisonai.realtime.send")
    @_guard("Realtime")
    def realtime_send(
        session_id: str,
        message: str,
    ) -> str:
        """Send message to realtime session."""
        realtime_send = _cap("realtime_send")
        result = realtime_send(
            session_id=session_id,
            event_type="conversation.item.create",
            data=message,
        )
        return str(result)
    
    logger.info("Registered extended capability MCP tools")
