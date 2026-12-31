"""
RAG command group for PraisonAI CLI.

Provides RAG (Retrieval Augmented Generation) commands:
- index: Build/update an index from sources
- query: One-shot question -> answer with citations
- chat: Interactive RAG chat loop
- eval: Evaluate retrieval quality
- serve: Start RAG microservice (optional)

All commands support --profile for performance profiling using the existing
praisonai profile infrastructure.
"""

import copy
import os

import typer
from typing import Optional, List
from pathlib import Path
from contextlib import contextmanager
from dataclasses import replace

app = typer.Typer(help="RAG (Retrieval Augmented Generation) commands")


_BOOL_VALUES = {
    "1": True, "true": True, "yes": True, "on": True,
    "0": False, "false": False, "no": False, "off": False,
}


def _env_str(name: str) -> Optional[str]:
    raw = os.environ.get(name)
    value = raw.strip() if raw is not None else ""
    return value or None


def _parse_bool(raw: str, source: str) -> bool:
    parsed = _BOOL_VALUES.get(raw.strip().lower())
    if parsed is None:
        raise ValueError(f"Invalid {source}={raw!r}: expected true/false, 1/0, yes/no, or on/off")
    return parsed


def _parse_int(value, source: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, float)):
        raise ValueError(f"Invalid {source}={value!r}: expected an integer >= {minimum}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {source}={value!r}: expected an integer >= {minimum}") from exc
    if parsed < minimum:
        raise ValueError(f"Invalid {source}={value!r}: expected an integer >= {minimum}")
    return parsed


def _env_int(name: str, *, minimum: int = 1) -> Optional[int]:
    raw = _env_str(name)
    if raw is None:
        return None
    return _parse_int(raw, name, minimum=minimum)


def _file_opt(file_config: Optional[dict], *paths):
    if not isinstance(file_config, dict):
        return None
    for path in paths:
        cur = file_config
        for part in path:
            cur = cur.get(part) if isinstance(cur, dict) else None
        if cur is not None:
            return cur
    return None


def _resolve_collection(collection: Optional[str], file_config: Optional[dict] = None) -> str:
    """Resolve collection: CLI option > PRAISONAI_COLLECTION > config file > 'default'."""
    if collection is not None:
        return collection
    if (env_val := _env_str("PRAISONAI_COLLECTION")) is not None:
        return env_val
    file_val = _file_opt(
        file_config,
        ("knowledge", "collection"),
        ("knowledge", "vector_store", "config", "collection_name"),
        ("collection",),
    )
    return file_val.strip() if isinstance(file_val, str) and file_val.strip() else "default"


def _resolve_rag_settings(
    file_config: Optional[dict] = None,
    *,
    collection: Optional[str] = None,
    top_k: Optional[int] = None,
    hybrid: Optional[bool] = None,
    rerank: Optional[bool] = None,
    model: Optional[str] = None,
) -> tuple[str, int, bool, bool, Optional[str]]:
    """Resolve the five documented RAG settings: CLI > env > config file > default."""
    resolved_collection = _resolve_collection(collection, file_config)

    if top_k is not None:
        resolved_top_k = top_k
    elif (env_top_k := _env_int("PRAISONAI_TOP_K", minimum=1)) is not None:
        resolved_top_k = env_top_k
    elif (file_top_k := _file_opt(file_config, ("retrieval", "top_k"), ("rag", "top_k"), ("top_k",))) is not None:
        resolved_top_k = _parse_int(file_top_k, "top_k", minimum=1)
    else:
        resolved_top_k = 5

    def _resolve_bool(cli_val: Optional[bool], env_name: str, *file_paths) -> Optional[bool]:
        if cli_val is not None:
            return cli_val
        if (env_raw := _env_str(env_name)) is not None:
            return _parse_bool(env_raw, env_name)
        file_val = _file_opt(file_config, *file_paths)
        if file_val is None:
            return None
        return _parse_bool(file_val, file_paths[-1][-1]) if isinstance(file_val, str) else bool(file_val)

    resolved_hybrid_opt = _resolve_bool(hybrid, "PRAISONAI_HYBRID", ("retrieval", "hybrid"), ("hybrid",))
    if resolved_hybrid_opt is not None:
        resolved_hybrid = resolved_hybrid_opt
    else:
        file_strategy = _file_opt(file_config, ("knowledge", "retrieval", "strategy"))
        resolved_hybrid = isinstance(file_strategy, str) and file_strategy.strip().lower() == "hybrid"

    resolved_rerank = bool(
        _resolve_bool(rerank, "PRAISONAI_RERANK", ("retrieval", "rerank"), ("rag", "rerank"), ("rerank",))
    )

    if model is not None:
        resolved_model = model
    elif (env_model := _env_str("PRAISONAI_MODEL")) is not None:
        resolved_model = env_model
    else:
        file_model = _file_opt(file_config, ("rag", "model"), ("model",))
        resolved_model = file_model.strip() if isinstance(file_model, str) and file_model.strip() else None

    return resolved_collection, resolved_top_k, resolved_hybrid, resolved_rerank, resolved_model


def _chroma_store_config(collection: str) -> dict:
    """On-disk Chroma path (canonical + legacy fallback), same as unified retrieval."""
    from praisonai_code.cli.configuration.paths import get_knowledge_store_path

    return {
        "provider": "chroma",
        "config": {
            "collection_name": collection,
            "path": get_knowledge_store_path(collection),
        },
    }


def _build_knowledge_config(
    file_config: Optional[dict],
    *,
    collection: str,
    collection_override: bool = False,
    hybrid: Optional[bool] = None,
    hybrid_override: bool = False,
    chunker: Optional[dict] = None,
) -> dict:
    """Build Knowledge config with strict CLI > env > config file > default precedence.

    Starts from a deep copy of ``file_config["knowledge"]`` so ``file_config`` is
    never mutated, then overlays resolved ``collection`` / ``hybrid`` settings.
    """
    raw_knowledge = file_config.get("knowledge") if isinstance(file_config, dict) else None
    knowledge_config = copy.deepcopy(raw_knowledge) if isinstance(raw_knowledge, dict) else {}

    existing_vs = knowledge_config.get("vector_store")
    if collection_override:
        if isinstance(existing_vs, dict):
            vs_cfg = existing_vs.get("config")
            if not isinstance(vs_cfg, dict):
                vs_cfg = {}
                existing_vs["config"] = vs_cfg
            vs_cfg["collection_name"] = collection
            if "collection" in vs_cfg:
                vs_cfg["collection"] = collection
            if existing_vs.get("provider") in (None, "chroma"):
                existing_vs["provider"] = "chroma"
                if not vs_cfg.get("path"):
                    vs_cfg["path"] = _chroma_store_config(collection)["config"]["path"]
        else:
            knowledge_config["vector_store"] = _chroma_store_config(collection)
        if "collection" in knowledge_config:
            knowledge_config["collection"] = collection
    elif not isinstance(existing_vs, dict):
        knowledge_config["vector_store"] = _chroma_store_config(collection)

    if hybrid is not None:
        if hybrid:
            if isinstance(knowledge_config.get("retrieval"), dict):
                knowledge_config["retrieval"]["strategy"] = "hybrid"
            else:
                knowledge_config["retrieval"] = {"strategy": "hybrid"}
        elif hybrid_override and isinstance(knowledge_config.get("retrieval"), dict):
            if knowledge_config["retrieval"].get("strategy") == "hybrid":
                knowledge_config["retrieval"]["strategy"] = "basic"

    if chunker is not None:
        merged_chunker = dict(chunker)
        file_chunker = knowledge_config.get("chunker")
        if isinstance(file_chunker, dict):
            merged_chunker.update(file_chunker)
        knowledge_config["chunker"] = merged_chunker

    return knowledge_config


@contextmanager
def rag_profiler(enabled: bool, profile_out: Optional[Path], profile_top: int = 20):
    """
    Context manager for RAG command profiling.
    
    Uses the existing praisonai.profiler infrastructure when available,
    falls back to basic timing if not.
    """
    from ._profiling import command_profiler
    with command_profiler("rag", enabled, profile_out, profile_top) as profile_data:
        yield profile_data


def _index_sources(console, knowledge, sources: List[str], collection: str, scope: dict) -> None:
    """Add each source and print what was stored. Exits with 1 unless every source was stored in full."""
    from rich.markup import escape
    from rich.progress import Progress, SpinnerColumn, TextColumn

    failed = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        for source in sources:
            task = progress.add_task(f"Indexing {source}...", total=None)
            try:
                result = knowledge.add(source, **scope)
                count = len(result.get("results", [])) if isinstance(result, dict) else 0
                if count:
                    if result.get("failed_chunks") or result.get("errors"):
                        failed.append(source)
                        console.print(
                            f"[yellow]![/yellow] Indexed {count} chunks from {source}, "
                            "but some files or chunks failed"
                        )
                    else:
                        console.print(f"[green]✓[/green] Indexed {source}: {count} chunks")
                else:
                    # Zero chunks is not success. Knowledge swallows per-file
                    # failures, so this is the only place a user can be told
                    # nothing was actually stored.
                    failed.append(source)
                    console.print(
                        f"[yellow]![/yellow] Indexed nothing from {source} "
                        "(no supported files, or every file failed)"
                    )
            except Exception as e:
                failed.append(source)
                console.print(f"[red]✗[/red] Failed to index {source}: {escape(str(e))}")
            progress.remove_task(task)

    if failed:
        console.print(
            f"\n[bold red]Indexing finished with {len(failed)} "
            f"failed source(s)[/bold red] Collection: {collection}"
        )
        raise typer.Exit(1)


@app.command("index")
def rag_index(
    sources: List[str] = typer.Argument(..., help="Source files, directories, or URLs to index"),
    collection: Optional[str] = typer.Option(None, "--collection", "-c", help="Collection/index name (env: PRAISONAI_COLLECTION)"),
    user_id: Optional[str] = typer.Option(None, "--user-id", "-u", help="User ID for scoping (Chroma; same as query)"),
    agent_id: Optional[str] = typer.Option(None, "--agent-id", "-a", help="Agent ID for scoping"),
    run_id: Optional[str] = typer.Option(None, "--run-id", "-r", help="Run ID for scoping"),
    chunking: str = typer.Option("recursive", "--chunking", help="Chunking strategy: token, sentence, recursive, semantic"),
    chunk_size: int = typer.Option(512, "--chunk-size", help="Chunk size in tokens"),
    config: Optional[Path] = typer.Option(None, "--config", "-f", help="Config file path"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    profile: bool = typer.Option(False, "--profile", help="Enable performance profiling"),
    profile_out: Optional[Path] = typer.Option(None, "--profile-out", help="Save profile to JSON file"),
    profile_top: int = typer.Option(20, "--profile-top", help="Top N items in profile"),
):
    """
    Index documents for RAG retrieval.
    
    This command uses the Knowledge substrate for indexing.
    Equivalent to: praisonai knowledge index
    
    Examples:
        praisonai rag index ./docs
        praisonai rag index paper.pdf --collection research
        praisonai rag index ./data --chunking semantic --chunk-size 256
        praisonai rag index ./docs --profile --profile-out ./profile.json
    """
    from rich.console import Console
    
    console = Console()
    
    with rag_profiler(profile, profile_out, profile_top) as profile_data:
        try:
            # Lazy import to avoid startup cost
            from praisonaiagents.knowledge import Knowledge
            from praisonai_code.cli.commands.retrieval import _load_config, resolve_scope

            file_config = _load_config(config)
            cli_collection = collection
            collection = _resolve_collection(cli_collection, file_config)

            # Build config - use unified knowledge path
            # --chunking and --chunk-size were declared, shown in this
            # command's own example, and never read: knowledge_config
            # carried only vector_store, so Knowledge used its defaults
            # (recursive / 512) whatever the user asked for.
            knowledge_config = _build_knowledge_config(
                file_config,
                collection=collection,
                collection_override=cli_collection is not None or _env_str("PRAISONAI_COLLECTION") is not None,
                chunker={
                    "type": chunking,
                    "chunk_size": chunk_size,
                },
            )
            scope = resolve_scope(
                file_config, user_id=user_id, agent_id=agent_id, run_id=run_id
            )

            # Initialize Knowledge
            knowledge = Knowledge(config=knowledge_config, verbose=verbose)
            _index_sources(console, knowledge, sources, collection, scope)
            console.print(f"\n[bold green]Indexing complete![/bold green] Collection: {collection}")
            if profile_data:
                profile_data["command"] = "rag index"
                profile_data["collection"] = collection
                profile_data["sources"] = sources
            
        except ImportError as e:
            console.print(f"[red]Error:[/red] Missing dependency: {e}")
            console.print("Install with: pip install 'praisonaiagents\\[knowledge]'")
            raise typer.Exit(1)
        except typer.Exit:
            # The failed-source summary above already raised typer.Exit(1);
            # let it through so we don't print a second, misleading "Error:" line.
            raise
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
            raise typer.Exit(1)


@app.command("query")
def rag_query(
    question: str = typer.Argument(..., help="Question to answer"),
    collection: Optional[str] = typer.Option(None, "--collection", "-c", help="Collection to query (env: PRAISONAI_COLLECTION)"),
    top_k: Optional[int] = typer.Option(None, "--top-k", "-k", help="Number of results to retrieve (env: PRAISONAI_TOP_K)"),
    hybrid: Optional[bool] = typer.Option(None, "--hybrid/--no-hybrid", help="Use hybrid retrieval (dense + BM25) (env: PRAISONAI_HYBRID)"),
    rerank: Optional[bool] = typer.Option(None, "--rerank/--no-rerank", help="Enable reranking of results (env: PRAISONAI_RERANK)"),
    citations: bool = typer.Option(True, "--citations/--no-citations", help="Include citations"),
    user_id: Optional[str] = typer.Option(None, "--user-id", "-u", help="User ID for scoping (use the same scope as index)"),
    agent_id: Optional[str] = typer.Option(None, "--agent-id", "-a", help="Agent ID for scoping"),
    run_id: Optional[str] = typer.Option(None, "--run-id", "-r", help="Run ID for scoping"),
    config: Optional[Path] = typer.Option(None, "--config", "-f", help="Config file path"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    profile: bool = typer.Option(False, "--profile", help="Enable performance profiling"),
    profile_out: Optional[Path] = typer.Option(None, "--profile-out", help="Save profile to JSON file"),
    profile_top: int = typer.Option(20, "--profile-top", help="Top N items in profile"),
):
    """
    Query the RAG system with a question.
    
    Examples:
        praisonai rag query "What is the main finding?"
        praisonai rag query "Summarize the document" --collection research
        praisonai rag query "Key points?" --top-k 10 --no-citations
        praisonai rag query "Summary?" --hybrid --rerank
        praisonai rag query "Summary?" --profile --profile-out ./profile.json
    """
    from rich.console import Console
    from rich.panel import Panel
    from rich.markdown import Markdown
    
    console = Console()
    
    with rag_profiler(profile, profile_out, profile_top) as profile_data:
        try:
            from praisonaiagents.knowledge import Knowledge
            from praisonaiagents.rag import RAG, RAGConfig
            from praisonaiagents.rag.models import RetrievalStrategy
            from praisonai_code.cli.commands.retrieval import _load_config, resolve_scope

            file_config = _load_config(config)
            cli_collection, cli_hybrid = collection, hybrid
            collection, top_k, hybrid, rerank, model = _resolve_rag_settings(
                file_config,
                collection=cli_collection,
                top_k=top_k,
                hybrid=cli_hybrid,
                rerank=rerank,
            )

            # Build config - use unified knowledge path
            knowledge_config = _build_knowledge_config(
                file_config,
                collection=collection,
                collection_override=cli_collection is not None or _env_str("PRAISONAI_COLLECTION") is not None,
                hybrid=hybrid,
                hybrid_override=cli_hybrid is not None or _env_str("PRAISONAI_HYBRID") is not None,
            )
            scope = resolve_scope(file_config, user_id=user_id, agent_id=agent_id, run_id=run_id)

            # Initialize
            knowledge = Knowledge(config=knowledge_config, verbose=verbose)

            # Determine retrieval strategy
            retrieval_strategy = RetrievalStrategy.HYBRID if hybrid else RetrievalStrategy.BASIC
            
            rag_config = RAGConfig(
                top_k=top_k,
                include_citations=citations,
                retrieval_strategy=retrieval_strategy,
                rerank=rerank,
                model=model,
            )
            rag = RAG(knowledge=knowledge, config=rag_config)
            
            # Query
            if verbose:
                strategy_str = "hybrid (dense + BM25)" if hybrid else "dense"
                rerank_str = " with reranking" if rerank else ""
                console.print(f"[dim]Querying collection '{collection}' using {strategy_str}{rerank_str}, top_k={top_k}...[/dim]")

            result = rag.query(question, **scope)

            # Display answer
            console.print(Panel(
                Markdown(result.answer),
                title="[bold]Answer[/bold]",
                border_style="green",
            ))
            
            # Display citations
            if citations and result.citations:
                console.print("\n[bold]Sources:[/bold]")
                for citation in result.citations:
                    score_str = f"[dim](score: {citation.score:.2f})[/dim]" if citation.score else ""
                    console.print(f"  [{citation.id}] {citation.source} {score_str}")
                    if verbose:
                        snippet = citation.text[:200] + "..." if len(citation.text) > 200 else citation.text
                        console.print(f"      [dim]{snippet}[/dim]")
            
            # Show metadata if verbose
            if verbose:
                console.print(f"\n[dim]Elapsed: {result.metadata.get('elapsed_seconds', 0):.2f}s[/dim]")
            
            if profile_data:
                profile_data["command"] = "rag query"
                profile_data["collection"] = collection
                profile_data["question"] = question
            
        except ImportError as e:
            console.print(f"[red]Error:[/red] Missing dependency: {e}")
            console.print("Install with: pip install 'praisonaiagents\\[knowledge]'")
            raise typer.Exit(1)
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
            if verbose:
                import traceback
                console.print(traceback.format_exc())
            raise typer.Exit(1)


@app.command("chat")
def rag_chat(
    collection: Optional[str] = typer.Option(None, "--collection", "-c", help="Collection to chat with (env: PRAISONAI_COLLECTION)"),
    top_k: Optional[int] = typer.Option(None, "--top-k", "-k", help="Number of results per query (env: PRAISONAI_TOP_K)"),
    hybrid: Optional[bool] = typer.Option(None, "--hybrid/--no-hybrid", help="Use hybrid retrieval (dense + BM25) (env: PRAISONAI_HYBRID)"),
    rerank: Optional[bool] = typer.Option(None, "--rerank/--no-rerank", help="Enable reranking of results (env: PRAISONAI_RERANK)"),
    user_id: Optional[str] = typer.Option(None, "--user-id", "-u", help="User ID for scoping (use the same scope as index)"),
    agent_id: Optional[str] = typer.Option(None, "--agent-id", "-a", help="Agent ID for scoping"),
    run_id: Optional[str] = typer.Option(None, "--run-id", "-r", help="Run ID for scoping"),
    config: Optional[Path] = typer.Option(None, "--config", "-f", help="Config file path"),
    stream: bool = typer.Option(True, "--stream/--no-stream", help="Stream responses"),
):
    """
    Interactive RAG chat session.
    
    Examples:
        praisonai rag chat
        praisonai rag chat --collection research
        praisonai rag chat --hybrid --rerank
        praisonai rag chat --no-stream
    """
    from rich.console import Console
    from rich.panel import Panel
    from rich.markdown import Markdown
    
    console = Console()
    
    try:
        from praisonaiagents.knowledge import Knowledge
        from praisonaiagents.rag import RAG, RAGConfig
        from praisonaiagents.rag.models import RetrievalStrategy
        from praisonai_code.cli.commands.retrieval import _load_config, resolve_scope

        file_config = _load_config(config)
        cli_collection, cli_hybrid = collection, hybrid
        collection, top_k, hybrid, rerank, model = _resolve_rag_settings(
            file_config,
            collection=cli_collection,
            top_k=top_k,
            hybrid=cli_hybrid,
            rerank=rerank,
        )

        # Build config - use unified knowledge path
        knowledge_config = _build_knowledge_config(
            file_config,
            collection=collection,
            collection_override=cli_collection is not None or _env_str("PRAISONAI_COLLECTION") is not None,
            hybrid=hybrid,
            hybrid_override=cli_hybrid is not None or _env_str("PRAISONAI_HYBRID") is not None,
        )
        scope = resolve_scope(file_config, user_id=user_id, agent_id=agent_id, run_id=run_id)
        
        # Initialize
        knowledge = Knowledge(config=knowledge_config)
        retrieval_strategy = RetrievalStrategy.HYBRID if hybrid else RetrievalStrategy.BASIC
        rag_config = RAGConfig(
            top_k=top_k,
            include_citations=True,
            stream=stream,
            retrieval_strategy=retrieval_strategy,
            rerank=rerank,
            model=model,
        )
        rag = RAG(knowledge=knowledge, config=rag_config)
        
        console.print(Panel(
            f"[bold]RAG Chat[/bold] - Collection: {collection}\n"
            "Type your questions. Use 'exit' or Ctrl+C to quit.",
            border_style="blue",
        ))
        
        while True:
            try:
                question = console.input("\n[bold blue]You:[/bold blue] ").strip()
                
                if not question:
                    continue
                if question.lower() in ("exit", "quit", "q"):
                    console.print("[dim]Goodbye![/dim]")
                    break
                
                console.print("\n[bold green]Assistant:[/bold green]")
                
                if stream:
                    # Stream response
                    full_response = ""
                    for chunk in rag.stream(question, **scope):
                        console.print(chunk, end="")
                        full_response += chunk
                    console.print()  # Newline after streaming
                    
                    # Get citations separately
                    citations = rag.get_citations(question, **scope)
                else:
                    result = rag.query(question, **scope)
                    console.print(Markdown(result.answer))
                    citations = result.citations
                
                # Show citations
                if citations:
                    console.print("\n[dim]Sources:[/dim]")
                    for c in citations[:3]:  # Show top 3
                        console.print(f"  [dim][{c.id}] {c.source}[/dim]")
                
            except KeyboardInterrupt:
                console.print("\n[dim]Goodbye![/dim]")
                break
            except Exception as e:
                console.print(f"[red]Error:[/red] {e}")
        
    except ImportError as e:
        console.print(f"[red]Error:[/red] Missing dependency: {e}")
        console.print("Install with: pip install 'praisonaiagents\\[knowledge]'")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)


@app.command("eval")
def rag_eval(
    test_file: Path = typer.Argument(..., help="JSON file with test queries"),
    collection: Optional[str] = typer.Option(None, "--collection", "-c", help="Collection to evaluate (env: PRAISONAI_COLLECTION)"),
    top_k: Optional[int] = typer.Option(None, "--top-k", "-k", help="Number of results to retrieve (env: PRAISONAI_TOP_K)"),
    user_id: Optional[str] = typer.Option(None, "--user-id", "-u", help="User ID for scoping (use the same scope as index)"),
    agent_id: Optional[str] = typer.Option(None, "--agent-id", "-a", help="Agent ID for scoping"),
    run_id: Optional[str] = typer.Option(None, "--run-id", "-r", help="Run ID for scoping"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output results to file"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    profile: bool = typer.Option(False, "--profile", help="Enable performance profiling"),
    profile_out: Optional[Path] = typer.Option(None, "--profile-out", help="Save profile to JSON file"),
    profile_top: int = typer.Option(20, "--profile-top", help="Top N items in profile"),
):
    """
    Evaluate RAG retrieval quality.
    
    Test file format (JSON):
    [
        {"query": "What is X?", "expected_doc": "doc1.pdf", "expected_answer_contains": "answer"},
        ...
    ]
    
    Examples:
        praisonai rag eval golden_queries.json
        praisonai rag eval tests.json --collection research --output results.json
        praisonai rag eval tests.json --profile --profile-out ./profile.json
    """
    import json
    from rich.console import Console
    from rich.table import Table
    
    console = Console()
    
    with rag_profiler(profile, profile_out, profile_top) as profile_data:
        try:
            from praisonaiagents.knowledge import Knowledge
            from praisonaiagents.rag import RAG, RAGConfig
            from praisonaiagents.rag.models import RetrievalStrategy

            # Load test file
            if not test_file.exists():
                console.print(f"[red]Error:[/red] Test file not found: {test_file}")
                raise typer.Exit(1)

            with open(test_file) as f:
                tests = json.load(f)

            if not isinstance(tests, list):
                console.print("[red]Error:[/red] Test file must contain a JSON array")
                raise typer.Exit(1)

            collection, top_k, hybrid, rerank, model = _resolve_rag_settings(
                collection=collection,
                top_k=top_k,
            )

            # Build config - use unified knowledge path
            knowledge_config = {
                "vector_store": _chroma_store_config(collection),
            }
            if hybrid:
                knowledge_config["retrieval"] = {
                    "strategy": "hybrid",
                }

            from praisonai_code.cli.commands.retrieval import resolve_scope

            scope = resolve_scope(user_id=user_id, agent_id=agent_id, run_id=run_id)

            # Initialize
            knowledge = Knowledge(config=knowledge_config, verbose=verbose)
            retrieval_strategy = RetrievalStrategy.HYBRID if hybrid else RetrievalStrategy.BASIC
            rag_config = RAGConfig(
                top_k=top_k,
                include_citations=True,
                retrieval_strategy=retrieval_strategy,
                rerank=rerank,
                model=model,
            )
            rag = RAG(knowledge=knowledge, config=rag_config)
            
            # Run evaluation
            results = []
            passed = 0
            failed = 0
            
            console.print(f"\n[bold]Evaluating {len(tests)} queries...[/bold]\n")
            
            for i, test in enumerate(tests):
                query = test.get("query", "")
                expected_doc = test.get("expected_doc", "")
                expected_contains = test.get("expected_answer_contains", "")
                
                result = rag.query(query, **scope)
                
                # Check if expected doc is in citations
                doc_found = any(
                    expected_doc in c.source for c in result.citations
                ) if expected_doc else True
                
                # Check if answer contains expected text
                answer_ok = (
                    expected_contains.lower() in result.answer.lower()
                ) if expected_contains else True
                
                test_passed = doc_found and answer_ok
                
                if test_passed:
                    passed += 1
                    status = "[green]PASS[/green]"
                else:
                    failed += 1
                    status = "[red]FAIL[/red]"
                
                results.append({
                    "query": query,
                    "passed": test_passed,
                    "doc_found": doc_found,
                    "answer_ok": answer_ok,
                    "answer": result.answer[:200],
                    "citations": [c.source for c in result.citations],
                })
                
                if verbose:
                    console.print(f"  {status} Query: {query[:50]}...")
            
            # Summary table
            table = Table(title="Evaluation Results")
            table.add_column("Metric", style="bold")
            table.add_column("Value")
            
            table.add_row("Total Tests", str(len(tests)))
            table.add_row("Passed", f"[green]{passed}[/green]")
            table.add_row("Failed", f"[red]{failed}[/red]")
            table.add_row("Pass Rate", f"{passed/len(tests)*100:.1f}%")
            
            console.print(table)
            
            # Save results if output specified
            if output:
                with open(output, "w") as f:
                    json.dump(results, f, indent=2)
                console.print(f"\n[dim]Results saved to {output}[/dim]")
            
            # Exit with error if any failed
            if failed > 0:
                raise typer.Exit(1)
            
            if profile_data:
                profile_data["command"] = "rag eval"
                profile_data["collection"] = collection
                profile_data["test_file"] = str(test_file)
                profile_data["metrics"]["tests_total"] = len(tests)
                profile_data["metrics"]["tests_passed"] = passed
                profile_data["metrics"]["tests_failed"] = failed
            
        except ImportError as e:
            console.print(f"[red]Error:[/red] Missing dependency: {e}")
            console.print("Install with: pip install 'praisonaiagents\\[knowledge]'")
            raise typer.Exit(1)
        except typer.Exit:
            raise
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
            if verbose:
                import traceback
                console.print(traceback.format_exc())
            raise typer.Exit(1)


@app.command("serve")
def rag_serve(
    collection: Optional[str] = typer.Option(None, "--collection", "-c", help="Collection to serve (env: PRAISONAI_COLLECTION)"),
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind"),
    port: int = typer.Option(8080, "--port", "-p", help="Port to bind"),
    hybrid: Optional[bool] = typer.Option(None, "--hybrid/--no-hybrid", help="Use hybrid retrieval (dense + BM25) (env: PRAISONAI_HYBRID)"),
    rerank: Optional[bool] = typer.Option(None, "--rerank/--no-rerank", help="Enable reranking of results (env: PRAISONAI_RERANK)"),
    openai_compat: bool = typer.Option(False, "--openai-compat", help="Enable OpenAI-compatible /v1/chat/completions endpoint"),
    config: Optional[Path] = typer.Option(None, "--config", "-f", help="Config file path"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    profile: bool = typer.Option(False, "--profile", help="Enable performance profiling"),
    profile_out: Optional[Path] = typer.Option(None, "--profile-out", help="Save profile to JSON file"),
    profile_top: int = typer.Option(20, "--profile-top", help="Top N items in profile"),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", envvar="PRAISONAI_SERVE_API_KEY",
        help="API key required on every route but /health (needed for a non-loopback host)",
    ),
):
    """
    Start RAG microservice API.
    
    DEPRECATED: Use `praisonai serve rag` instead.
    
    Endpoints:
        GET  /health - Health check
        POST /rag/query - Query with JSON body {"question": "...", "top_k": 5, "hybrid": false}
        POST /rag/chat - Streaming chat (SSE)
        POST /v1/chat/completions - OpenAI-compatible endpoint (with --openai-compat)
    
    Examples:
        praisonai rag serve
        praisonai rag serve --collection research --port 9000
        praisonai rag serve --hybrid --rerank
        praisonai rag serve --openai-compat --port 8080
        praisonai rag serve --profile --profile-out ./profile.json
    """
    import sys
    
    # Print deprecation warning
    print("\n\033[93m⚠ DEPRECATION WARNING:\033[0m", file=sys.stderr)
    print("\033[93m'praisonai rag serve' is deprecated and will be removed in a future version.\033[0m", file=sys.stderr)
    print("\033[93mPlease use 'praisonai serve rag' instead.\033[0m\n", file=sys.stderr)
    
    _run_rag_server(
        collection=collection, host=host, port=port, hybrid=hybrid, rerank=rerank,
        openai_compat=openai_compat, config=config, verbose=verbose, profile=profile,
        profile_out=profile_out, profile_top=profile_top, api_key=api_key,
    )


def _run_rag_server(
    collection: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    hybrid: Optional[bool] = None,
    rerank: Optional[bool] = None,
    openai_compat: bool = False,
    config: Optional[Path] = None,
    verbose: bool = False,
    profile: bool = False,
    profile_out: Optional[Path] = None,
    profile_top: int = 20,
    api_key: Optional[str] = None,
) -> None:
    """Serve the RAG API for ``praisonai serve rag`` and ``praisonai rag serve``."""
    from rich.console import Console
    
    console = Console()
    
    with rag_profiler(profile, profile_out, profile_top) as profile_data:
        try:
            import uvicorn
            from fastapi import FastAPI, HTTPException
            from fastapi.responses import StreamingResponse
            from pydantic import BaseModel, Field
            from typing import List as TypingList, Optional as TypingOptional
        except ImportError:
            console.print("[red]Error:[/red] FastAPI/uvicorn not installed")
            console.print("Install with: pip install 'praisonai\\[api]'")
            raise typer.Exit(1)
        
        try:
            from praisonaiagents.knowledge import Knowledge
            from praisonaiagents.rag import RAG, RAGConfig
            from praisonaiagents.rag.models import RetrievalStrategy
            from praisonai_code.cli.commands.retrieval import _load_config, resolve_scope

            file_config = _load_config(config)
            cli_collection, cli_hybrid = collection, hybrid
            collection, top_k, hybrid, rerank, model = _resolve_rag_settings(
                file_config,
                collection=cli_collection,
                hybrid=cli_hybrid,
                rerank=rerank,
            )

            # Build config - use unified knowledge path
            knowledge_config = _build_knowledge_config(
                file_config,
                collection=collection,
                collection_override=cli_collection is not None or _env_str("PRAISONAI_COLLECTION") is not None,
                hybrid=hybrid,
                hybrid_override=cli_hybrid is not None or _env_str("PRAISONAI_HYBRID") is not None,
            )
            scope = resolve_scope(file_config)
            
            # Initialize
            knowledge = Knowledge(config=knowledge_config, verbose=verbose)
            retrieval_strategy = RetrievalStrategy.HYBRID if hybrid else RetrievalStrategy.BASIC
            rag_config = RAGConfig(
                top_k=top_k,
                retrieval_strategy=retrieval_strategy,
                rerank=rerank,
                model=model,
            )
            rag = RAG(knowledge=knowledge, config=rag_config)
            
            # Create FastAPI app
            api = FastAPI(
                title="PraisonAI RAG API",
                version="1.0.0",
                description="RAG microservice with hybrid retrieval and OpenAI-compatible mode",
            )
            
            # Request/Response models
            class QueryRequest(BaseModel):
                question: str
                top_k: int = Field(default=rag_config.top_k)
                include_citations: bool = True
                hybrid: bool = Field(default=False, description="Use hybrid retrieval")
                rerank: bool = Field(default=False, description="Enable reranking")
            
            class CitationModel(BaseModel):
                id: str
                source: str
                text: str
                score: float = 0.0
                doc_id: TypingOptional[str] = None
                chunk_id: TypingOptional[str] = None
            
            class QueryResponse(BaseModel):
                answer: str
                citations: TypingList[CitationModel]
                metadata: dict
            
            # OpenAI-compatible models
            class ChatMessage(BaseModel):
                role: str
                content: str
            
            class ChatCompletionRequest(BaseModel):
                model: str = "rag"
                messages: TypingList[ChatMessage]
                temperature: float = 0.7
                max_tokens: TypingOptional[int] = None
                stream: bool = False
                rag: bool = Field(default=True, description="Enable RAG retrieval")
            
            class ChatCompletionChoice(BaseModel):
                index: int
                message: ChatMessage
                finish_reason: str = "stop"
            
            class ChatCompletionResponse(BaseModel):
                id: str
                object: str = "chat.completion"
                created: int
                model: str
                choices: TypingList[ChatCompletionChoice]
                usage: dict = Field(default_factory=dict)
            
            @api.get("/health")
            def health():
                return {
                    "status": "healthy",
                    "collection": collection,
                    "hybrid": hybrid,
                    "rerank": rerank,
                    "openai_compat": openai_compat,
                }
            
            def rag_for(request: QueryRequest) -> RAG:
                """A pipeline with this request's options, so they never reach another request."""
                return RAG(knowledge=knowledge, llm=rag.llm, config=replace(
                    rag_config,
                    top_k=request.top_k,
                    include_citations=request.include_citations,
                    retrieval_strategy=RetrievalStrategy.HYBRID if request.hybrid else retrieval_strategy,
                    rerank=request.rerank or rerank,
                ))
            
            @api.post("/rag/query", response_model=QueryResponse)
            def query_endpoint(request: QueryRequest):
                try:
                    result = rag_for(request).query(request.question, **scope)
                    
                    return QueryResponse(
                        answer=result.answer,
                        citations=[
                            CitationModel(
                                id=c.id,
                                source=c.source,
                                text=c.text,
                                score=c.score,
                                doc_id=c.doc_id,
                                chunk_id=c.chunk_id,
                            )
                            for c in result.citations
                        ],
                        metadata=result.metadata,
                    )
                except Exception as e:
                    raise HTTPException(status_code=500, detail=str(e))
            
            @api.post("/rag/chat")
            def chat_endpoint(request: QueryRequest):
                """Streaming RAG chat endpoint using Server-Sent Events."""
                import json as json_lib
                
                def generate():
                    try:
                        pipeline = rag_for(request)
                        for chunk in pipeline.stream(request.question, **scope):
                            yield f"data: {json_lib.dumps({'content': chunk})}\n\n"
                        
                        # Send citations at the end
                        if request.include_citations:
                            citations = pipeline.get_citations(request.question, **scope)
                            yield f"data: {json_lib.dumps({'citations': [c.to_dict() for c in citations]})}\n\n"
                        
                        yield "data: [DONE]\n\n"
                    except Exception as e:
                        yield f"data: {json_lib.dumps({'error': str(e)})}\n\n"
                
                return StreamingResponse(
                    generate(),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
                )
            
            # OpenAI-compatible endpoint (only if enabled)
            if openai_compat:
                @api.post("/v1/chat/completions")
                def openai_chat_completions(request: ChatCompletionRequest):
                    """OpenAI-compatible chat completions endpoint with RAG."""
                    import time as time_module
                    import uuid
                    
                    try:
                        # Extract the last user message as the question
                        user_messages = [m for m in request.messages if m.role == "user"]
                        if not user_messages:
                            raise HTTPException(status_code=400, detail="No user message found")
                        
                        question = user_messages[-1].content
                        
                        # Use RAG if enabled
                        if request.rag:
                            result = rag.query(question, **scope)
                            answer = result.answer
                        else:
                            # Direct LLM call without RAG
                            if rag.llm:
                                answer = rag._generate(question)
                            else:
                                answer = "LLM not available"
                        
                        response = ChatCompletionResponse(
                            id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
                            created=int(time_module.time()),
                            model=request.model,
                            choices=[
                                ChatCompletionChoice(
                                    index=0,
                                    message=ChatMessage(role="assistant", content=answer),
                                    finish_reason="stop",
                                )
                            ],
                            usage={
                                "prompt_tokens": 0,  # Not tracked
                                "completion_tokens": 0,
                                "total_tokens": 0,
                            },
                        )
                        
                        return response
                    except HTTPException:
                        raise
                    except Exception as e:
                        raise HTTPException(status_code=500, detail=str(e))
            
            # Print startup info
            console.print("\n[bold green]Starting RAG API server[/bold green]")
            console.print(f"  Collection: {collection}")
            console.print(f"  Hybrid retrieval: {'enabled' if hybrid else 'disabled'}")
            console.print(f"  Reranking: {'enabled' if rerank else 'disabled'}")
            console.print(f"  OpenAI-compat: {'enabled' if openai_compat else 'disabled'}")
            console.print(f"  URL: http://{host}:{port}")
            console.print(f"  Docs: http://{host}:{port}/docs")
            console.print("\n[dim]Endpoints:[/dim]")
            console.print("  GET  /health")
            console.print("  POST /rag/query")
            console.print("  POST /rag/chat (SSE streaming)")
            if openai_compat:
                console.print("  POST /v1/chat/completions (OpenAI-compatible)")
            console.print()
            
            if profile_data:
                profile_data["command"] = "rag serve"
                profile_data["collection"] = collection
                profile_data["hybrid"] = hybrid
                profile_data["rerank"] = rerank
                profile_data["openai_compat"] = openai_compat
            
            from praisonaiagents.agent.launch_security import require_bind_token
            from praisonaiagents.agent.origin_guard import guard_loopback_requests

            if api_key is None:  # `praisonai serve rag` has no --api-key option
                api_key = os.environ.get("PRAISONAI_SERVE_API_KEY")
            require_bind_token(host, api_key, server="praisonai rag server", hint="Set PRAISONAI_SERVE_API_KEY (or pass --api-key to `rag serve`)")
            if api_key:
                from praisonai._api_auth import build_api_key_middleware

                api.add_middleware(build_api_key_middleware(api_key, {"/health"}))
            uvicorn.run(guard_loopback_requests(api, host), host=host, port=port)
            
        except ImportError as e:
            console.print(f"[red]Error:[/red] Missing dependency: {e}")
            console.print("Install with: pip install 'praisonaiagents\\[knowledge]'")
            raise typer.Exit(1)
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
            if verbose:
                import traceback
                console.print(traceback.format_exc())
            raise typer.Exit(1)
