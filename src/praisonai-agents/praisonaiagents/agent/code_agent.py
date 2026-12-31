"""CodeAgent - Code generation, execution, review, and refactoring with sandboxing."""

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Union
import asyncio
import logging
from praisonaiagents._logging import get_logger
from ..llm.model_providers import DEFAULT_MODEL

_GENERATE_SYSTEM_PROMPT = (
    "You are an expert {language} programmer.\n"
    "Generate clean, well-documented, production-ready code.\n"
    "Only output the code, no explanations unless asked.\n"
    "Follow best practices and coding standards."
)

@dataclass
class CodeConfig:
    """Configuration for CodeAgent.
    
    Attributes:
        sandbox: Enable sandboxed execution (default: True for safety)
        timeout: Execution timeout in seconds
        allowed_languages: List of allowed programming languages
        max_output_length: Maximum output length in characters
        working_directory: Working directory for code execution
        environment: Environment variables for execution
    """
    sandbox: bool = True
    timeout: int = 30
    allowed_languages: List[str] = field(default_factory=lambda: ["python"])
    max_output_length: int = 10000
    working_directory: Optional[str] = None
    environment: Dict[str, str] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {k: v for k, v in asdict(self).items() if v is not None}

class CodeAgent:
    """Agent for code generation, execution, review, and refactoring.
    
    This agent provides capabilities for:
    - Generating code from natural language descriptions
    - Executing code in a sandboxed environment
    - Reviewing code for issues and improvements
    - Refactoring and fixing code
    - Explaining code functionality
    
    Example:
        ```python
        from praisonaiagents import CodeAgent
        
        agent = CodeAgent(name="Coder")
        
        # Generate code
        code = agent.generate("Write a function to calculate fibonacci")
        
        # Execute code
        result = agent.execute("print('Hello, World!')")
        
        # Review code
        review = agent.review(code)
        ```
    """
    
    def __init__(
        self,
        name: str = "CodeAgent",
        llm: Optional[str] = None,  # Deprecated alias for model=
        model: Optional[str] = None,
        code: Optional[Union[bool, Dict, CodeConfig]] = None,
        instructions: Optional[str] = None,
        verbose: bool = True,
        **kwargs
    ):
        """Initialize CodeAgent.
        
        Args:
            name: Agent name
            llm: Deprecated alias for model=. Passing both raises TypeError.
            model: Model to use (default: gpt-6-luna)
            code: Code configuration (bool, dict, or CodeConfig)
            instructions: System instructions
            verbose: Enable verbose output
            **kwargs: Additional arguments
        """
        from ..utils.model_alias import resolve_model_name
        self.name = name
        self.llm = resolve_model_name(llm, model, "CodeAgent") or DEFAULT_MODEL
        self.instructions = instructions
        self.verbose = verbose
        
        # Resolve configuration (Precedence Ladder)
        if code is None or code is True:
            self._code_config = CodeConfig()
        elif isinstance(code, dict):
            self._code_config = CodeConfig(**code)
        elif isinstance(code, CodeConfig):
            self._code_config = code
        else:
            self._code_config = CodeConfig()
        
        # Lazy-loaded dependencies
        self._litellm = None
        self._console = None
        
        # Configure logging
        self._logger = get_logger(f"CodeAgent.{name}")
        if not verbose:
            self._logger.setLevel(logging.WARNING)
    
    @property
    def console(self):
        """Lazy load Rich console."""
        if self._console is None:
            try:
                from rich.console import Console
                self._console = Console()
            except ImportError:
                pass
        return self._console
    
    @property
    def litellm(self):
        """Lazy load litellm."""
        if self._litellm is None:
            try:
                import litellm
                self._litellm = litellm
            except ImportError:
                raise ImportError(
                    "litellm required for CodeAgent. "
                    "Install with: pip install litellm"
                )
        return self._litellm
    
    def _log(self, message: str, style: str = ""):
        """Log message if verbose."""
        if self.verbose and self.console:
            self.console.print(f"[{style}]{message}[/{style}]" if style else message)

    def _prepare_completion_params(
        self,
        messages: List[Dict[str, str]],
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build and normalize litellm completion kwargs for the target model."""
        from ..eval.grader import _normalize_litellm_params

        params: Dict[str, Any] = {
            "model": kwargs.get("model") or self.llm,
            "messages": messages,
            **{k: v for k, v in kwargs.items() if k != "model"},
        }
        return _normalize_litellm_params(params)

    def _ask(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        start_log: Optional[str] = None,
        done_log: Optional[str] = None,
        include_instructions: bool = False,
        is_async: bool = False,
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Send a prompt to the LLM and return the response content (sync or async)."""
        if start_log:
            self._log(start_log, "cyan")
        if include_instructions and self.instructions:
            system_prompt = f"{system_prompt}\n\nAdditional instructions: {self.instructions}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        params = self._prepare_completion_params(messages, kwargs or {})

        def _extract(response: Any) -> str:
            if not response.choices or response.choices[0].message is None:
                raise ValueError("LLM returned empty or filtered response")
            content = response.choices[0].message.content
            if done_log:
                self._log(done_log, "green")
            return content

        if is_async:
            async def _run() -> str:
                return _extract(await self.litellm.acompletion(**params))

            return _run()

        return _extract(self.litellm.completion(**params))
    
    # =========================================================================
    # Code Generation Methods
    # =========================================================================
    
    def generate(self, prompt: str, language: str = "python", **kwargs) -> str:
        """Generate code from natural language description.
        
        Args:
            prompt: Natural language description of desired code
            language: Target programming language
            **kwargs: Additional arguments for LLM
            
        Returns:
            Generated code as string
        """
        return self._ask(
            _GENERATE_SYSTEM_PROMPT.format(language=language),
            prompt,
            start_log=f"Generating {language} code...",
            done_log="Code generated successfully",
            include_instructions=True,
            kwargs=kwargs,
        )
    
    def generate_code(self, prompt: str, language: str = "python", **kwargs) -> str:
        """Alias for generate() method."""
        return self.generate(prompt, language, **kwargs)
    
    async def agenerate(self, prompt: str, language: str = "python", **kwargs) -> str:
        """Generate code asynchronously.
        
        Args:
            prompt: Natural language description
            language: Target programming language
            **kwargs: Additional arguments
            
        Returns:
            Generated code as string
        """
        return await self._ask(
            _GENERATE_SYSTEM_PROMPT.format(language=language),
            prompt,
            start_log=f"Generating {language} code (async)...",
            done_log="Code generated successfully",
            include_instructions=True,
            is_async=True,
            kwargs=kwargs,
        )
    
    # =========================================================================
    # Code Execution Methods
    # =========================================================================
    
    def execute(self, code: str, language: str = "python", **kwargs) -> Dict[str, Any]:
        """Execute code in sandboxed environment.
        
        Args:
            code: Code to execute
            language: Programming language
            **kwargs: Additional execution options
            
        Returns:
            Dictionary with stdout, stderr, return_code, and execution_time
        """
        if language not in self._code_config.allowed_languages:
            return {
                "stdout": "",
                "stderr": f"Language '{language}' not allowed. Allowed: {self._code_config.allowed_languages}",
                "return_code": 1,
                "execution_time": 0
            }
        
        self._log(f"Executing {language} code...", "cyan")
        
        if language == "python":
            return self._execute_python(code, **kwargs)
        else:
            return {
                "stdout": "",
                "stderr": f"Execution for '{language}' not implemented",
                "return_code": 1,
                "execution_time": 0
            }
    
    def execute_code(self, code: str, language: str = "python", **kwargs) -> Dict[str, Any]:
        """Alias for execute() method."""
        return self.execute(code, language, **kwargs)
    
    def _execute_python(self, code: str, **kwargs) -> Dict[str, Any]:
        """Execute Python code."""
        import time
        from praisonaiagents.tools import python_tools

        start_time = time.time()
        # CodeConfig.sandbox is the operator's choice of mode.
        run = python_tools.execute_code if self._code_config.sandbox else python_tools._execute_code_in_process
        result = run(
            code,
            timeout=self._code_config.timeout,
            max_output_size=self._code_config.max_output_length,
        )
        execution_time = time.time() - start_time

        if result.get("success"):
            self._log(f"Execution completed in {execution_time:.2f}s", "green")

        return {
            "stdout": (result.get("stdout") or "")[: self._code_config.max_output_length],
            "stderr": (result.get("stderr") or "")[: self._code_config.max_output_length],
            "return_code": 0 if result.get("success") else 1,
            "execution_time": execution_time,
        }
    
    async def aexecute(self, code: str, language: str = "python", **kwargs) -> Dict[str, Any]:
        """Execute code asynchronously.
        
        Args:
            code: Code to execute
            language: Programming language
            **kwargs: Additional options
            
        Returns:
            Execution result dictionary
        """
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.execute(code, language, **kwargs))
    
    # =========================================================================
    # Code Review Methods
    # =========================================================================
    
    def review(self, code: str, language: str = "python", **kwargs) -> str:
        """Review code for issues, bugs, and improvements.
        
        Args:
            code: Code to review
            language: Programming language
            **kwargs: Additional arguments
            
        Returns:
            Review feedback as string
        """
        system_prompt = f"""You are an expert {language} code reviewer.
Analyze the code for:
1. Bugs and potential issues
2. Security vulnerabilities
3. Performance problems
4. Code style and best practices
5. Suggestions for improvement

Provide clear, actionable feedback."""
        return self._ask(
            system_prompt,
            f"Review this {language} code:\n\n```{language}\n{code}\n```",
            start_log="Reviewing code...",
            done_log="Review completed",
            kwargs=kwargs,
        )
    
    # =========================================================================
    # Code Explanation Methods
    # =========================================================================
    
    def explain(self, code: str, language: str = "python", **kwargs) -> str:
        """Explain what code does in plain language.
        
        Args:
            code: Code to explain
            language: Programming language
            **kwargs: Additional arguments
            
        Returns:
            Explanation as string
        """
        system_prompt = f"""You are an expert {language} programmer and teacher.
Explain the code in clear, simple terms that anyone can understand.
Include:
1. What the code does overall
2. Key components and their purpose
3. How data flows through the code
4. Any important patterns or techniques used"""
        return self._ask(
            system_prompt,
            f"Explain this {language} code:\n\n```{language}\n{code}\n```",
            start_log="Explaining code...",
            done_log="Explanation completed",
            kwargs=kwargs,
        )
    
    # =========================================================================
    # Code Refactoring Methods
    # =========================================================================
    
    def refactor(self, code: str, instructions: str = "", language: str = "python", **kwargs) -> str:
        """Refactor code to improve quality.
        
        Args:
            code: Code to refactor
            instructions: Specific refactoring instructions
            language: Programming language
            **kwargs: Additional arguments
            
        Returns:
            Refactored code as string
        """
        system_prompt = f"""You are an expert {language} programmer.
Refactor the code to improve:
1. Readability and maintainability
2. Performance where possible
3. Code organization
4. Following best practices

Only output the refactored code."""
        user_prompt = f"Refactor this {language} code:\n\n```{language}\n{code}\n```"
        if instructions:
            user_prompt += f"\n\nSpecific instructions: {instructions}"
        return self._ask(
            system_prompt,
            user_prompt,
            start_log="Refactoring code...",
            done_log="Refactoring completed",
            kwargs=kwargs,
        )
    
    # =========================================================================
    # Bug Fixing Methods
    # =========================================================================
    
    def fix(self, code: str, error: str = "", language: str = "python", **kwargs) -> str:
        """Fix bugs in code.
        
        Args:
            code: Code with bugs
            error: Error message or description of the bug
            language: Programming language
            **kwargs: Additional arguments
            
        Returns:
            Fixed code as string
        """
        system_prompt = f"""You are an expert {language} debugger.
Fix the bugs in the code. Only output the fixed code.
Ensure the fix:
1. Addresses the root cause
2. Doesn't introduce new bugs
3. Maintains existing functionality"""
        user_prompt = f"Fix this {language} code:\n\n```{language}\n{code}\n```"
        if error:
            user_prompt += f"\n\nError/Bug description: {error}"
        return self._ask(
            system_prompt,
            user_prompt,
            start_log="Fixing code...",
            done_log="Fix completed",
            kwargs=kwargs,
        )
