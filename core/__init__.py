"""SYNAPSE-0 core: public SDK surface.

Clean top-level imports:
    from core import SynapseClient, SynapseEngine, crystallize
"""
from core.adapter import SynapseClient, SynapseParsedResponse
from core.engine import SynapseEngine, SynapseFallbackError, crystallize

__all__ = [
    "SynapseClient",
    "SynapseParsedResponse",
    "SynapseEngine",
    "SynapseFallbackError",
    "crystallize",
]
