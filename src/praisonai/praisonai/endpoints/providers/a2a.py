"""
A2A Provider

Provider adapter for Agent-to-Agent protocol endpoints.
"""

from typing import Any, Dict, Iterator, List, Optional

from .base import BaseProvider, InvokeResult, HealthResult
from ..discovery import EndpointInfo, ProviderInfo


class A2AProvider(BaseProvider):
    """
    Provider adapter for A2A (Agent-to-Agent) protocol endpoints.
    
    A2A enables agent-to-agent communication following the A2A protocol spec.
    Supports discovery via /.well-known/agent.json and message passing.
    """
    
    provider_type = "a2a"
    
    def get_provider_info(self) -> ProviderInfo:
        """Get provider information."""
        return ProviderInfo(
            type=self.provider_type,
            name="A2A Protocol",
            description="Agent-to-Agent communication protocol",
            capabilities=["agent-card", "message-send", "task-management"],
        )
    
    def list_endpoints(self, tags: Optional[List[str]] = None) -> List[EndpointInfo]:
        """List available A2A agents."""
        # Try unified discovery first
        endpoints = self._discovered("sse")
        if endpoints is not None:
            return endpoints
        
        # Fallback: try agent card
        result = self._make_request("GET", "/.well-known/agent.json")
        
        if result.get("error"):
            return []
        
        agent_card = result.get("data", {})
        
        return [EndpointInfo(
            name=agent_card.get("name", "a2a-agent"),
            description=agent_card.get("description", "A2A Agent"),
            provider_type=self.provider_type,
            version=agent_card.get("version", "1.0.0"),
            streaming=["sse"] if agent_card.get("capabilities", {}).get("streaming") else ["none"],
            auth_modes=["none"],
            metadata={"agent_card": agent_card},
        )]
    
    def describe_endpoint(self, name: str) -> Optional[EndpointInfo]:
        """Get detailed information about an A2A agent."""
        # Get agent card
        result = self._make_request("GET", "/.well-known/agent.json")
        
        if result.get("error"):
            return None
        
        agent_card = result.get("data", {})
        
        return EndpointInfo(
            name=agent_card.get("name", name),
            description=agent_card.get("description", ""),
            provider_type=self.provider_type,
            version=agent_card.get("version", "1.0.0"),
            streaming=["sse"] if agent_card.get("capabilities", {}).get("streaming") else ["none"],
            auth_modes=["none"],
            metadata={
                "agent_card": agent_card,
                "skills": agent_card.get("skills", []),
                "capabilities": agent_card.get("capabilities", {}),
            },
        )
    
    @staticmethod
    def _message_body(
        method: str,
        input_data: Optional[Dict[str, Any]],
        config: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Build the JSON-RPC request for a user message."""
        import uuid
        
        message = input_data.get("message", "") if input_data else ""
        if not message and config:
            message = config.get("message", config.get("query", ""))
        
        return {
            "jsonrpc": "2.0",
            "method": method,
            "id": str(uuid.uuid4()),
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{"type": "text", "text": message}],
                },
            },
        }
    
    def invoke(
        self,
        name: str,
        input_data: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None,
        stream: bool = False,
    ) -> InvokeResult:
        """Send a message to an A2A agent."""
        body = self._message_body("message/send", input_data, config)
        result = self._make_request("POST", "/a2a", json_data=body)
        
        if result.get("error"):
            return self._failed(result)
        
        data = result.get("data", {})
        
        # Handle JSON-RPC response
        if "result" in data:
            return InvokeResult(
                ok=True,
                status="success",
                data=data["result"],
            )
        elif "error" in data:
            return self._failed(data)
        
        return InvokeResult(
            ok=True,
            status="success",
            data=data,
        )
    
    def invoke_stream(
        self,
        name: str,
        input_data: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Send a streaming message to an A2A agent."""
        body = self._message_body("message/stream", input_data, config)
        yield from self._stream_or_error("POST", "/a2a", body)
    
    def health(self) -> HealthResult:
        """Check A2A server health."""
        # Try status endpoint first
        result = self._make_request("GET", "/status")
        
        if not result.get("error"):
            data = result.get("data", {})
            return HealthResult(
                healthy=data.get("status") == "ok",
                status=data.get("status", "unknown"),
                server_name=data.get("name", "A2A Agent"),
                server_version=data.get("version"),
                provider_type=self.provider_type,
            )
        
        # Fallback: try agent card
        result = self._make_request("GET", "/.well-known/agent.json")
        
        if result.get("error"):
            return self._unhealthy(result)
        
        agent_card = result.get("data", {})
        return HealthResult(
            healthy=True,
            status="healthy",
            server_name=agent_card.get("name", "A2A Agent"),
            server_version=agent_card.get("version"),
            provider_type=self.provider_type,
        )
