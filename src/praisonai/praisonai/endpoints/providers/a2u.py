"""
A2U Provider

Provider adapter for Agent-to-User event stream endpoints.
"""

from typing import Any, Dict, Iterator, List, Optional

from .base import BaseProvider, InvokeResult, HealthResult
from ..discovery import EndpointInfo, ProviderInfo


class A2UProvider(BaseProvider):
    """
    Provider adapter for A2U (Agent-to-User) event stream endpoints.
    
    A2U provides a protocol surface for streaming agent events to users,
    typically via SSE or WebSocket. This enables real-time UI updates.
    """
    
    provider_type = "a2u"
    
    def get_provider_info(self) -> ProviderInfo:
        """Get provider information."""
        return ProviderInfo(
            type=self.provider_type,
            name="A2U Event Stream",
            description="Agent-to-User event streaming protocol",
            capabilities=["event-stream", "subscribe", "unsubscribe"],
        )
    
    def list_endpoints(self, tags: Optional[List[str]] = None) -> List[EndpointInfo]:
        """List available A2U event streams."""
        # Try unified discovery first
        endpoints = self._discovered("sse")
        if endpoints is not None:
            return endpoints
        
        # Fallback: check for events endpoint
        result = self._make_request("GET", "/a2u/info")
        
        if result.get("error"):
            # Return default event stream endpoint
            return [EndpointInfo(
                name="events",
                description="Agent event stream",
                provider_type=self.provider_type,
                streaming=["sse"],
                auth_modes=["none"],
            )]
        
        data = result.get("data", {})
        streams = data.get("streams", [{"name": "events", "description": "Agent event stream"}])
        
        endpoints = []
        for stream in streams:
            if isinstance(stream, str):  # the A2U server lists plain names
                stream = {"name": stream}
            endpoints.append(EndpointInfo(
                name=stream.get("name", "events"),
                description=stream.get("description", "Event stream"),
                provider_type=self.provider_type,
                streaming=["sse", "websocket"],
                auth_modes=["none"],
            ))
        
        return endpoints
    
    def describe_endpoint(self, name: str) -> Optional[EndpointInfo]:
        """Get detailed information about an A2U event stream."""
        endpoints = self.list_endpoints()
        for ep in endpoints:
            if ep.name == name:
                return ep
        
        # Return default info
        return EndpointInfo(
            name=name,
            description=f"Event stream: {name}",
            provider_type=self.provider_type,
            streaming=["sse"],
            auth_modes=["none"],
            metadata={
                "event_types": [
                    "agent.started",
                    "agent.thinking",
                    "agent.tool_call",
                    "agent.response",
                    "agent.completed",
                    "agent.error",
                ],
            },
        )
    
    def invoke(
        self,
        name: str,
        input_data: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None,
        stream: bool = False,
    ) -> InvokeResult:
        """Subscribe to an A2U event stream (returns subscription info)."""
        body = {
            "stream": name,
            "filters": input_data.get("filters", []) if input_data else [],
        }
        
        result = self._make_request("POST", "/a2u/subscribe", json_data=body)
        
        if result.get("error"):
            return self._failed(result)
        
        data = result.get("data", {})
        return InvokeResult(
            ok=True,
            status="subscribed",
            data={
                "subscription_id": data.get("subscription_id"),
                "stream_url": data.get("stream_url", f"{self.base_url}/a2u/events/{name}"),
            },
        )
    
    def invoke_stream(
        self,
        name: str,
        input_data: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream events from an A2U endpoint."""
        yield from self._stream_or_error("GET", f"/a2u/events/{name}", default_event="event")
    
    def health(self) -> HealthResult:
        """Check A2U server health."""
        result = self._make_request("GET", "/health")
        
        if result.get("error"):
            # Try a2u-specific health
            result = self._make_request("GET", "/a2u/health")
        
        if result.get("error"):
            return self._unhealthy(result)
        
        data = result.get("data", {})
        return HealthResult(
            healthy=True,
            status="healthy",
            server_name=data.get("server_name", "A2U Server"),
            server_version=data.get("version"),
            provider_type=self.provider_type,
        )
