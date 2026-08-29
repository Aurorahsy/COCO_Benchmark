"""Wire protocol adapters compile canonical requests and parse response streams."""

from .base import CapabilityDescriptor, CompiledRequest, ProtocolAdapter
from .openai_chat import OpenAIChatAdapter

__all__ = ["CapabilityDescriptor", "CompiledRequest", "OpenAIChatAdapter", "ProtocolAdapter"]
