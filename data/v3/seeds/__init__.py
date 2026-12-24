"""Public-knowledge and engineering seed-scenario adapters for Krino V3.

Seeds come from public, licence-verified sources.  A seed keeps its structured
facts and provenance; question derivation happens from the structured facts so
the gold answer is program-checkable where a program check exists, and carries
an explicit hook for teacher distillation where it does not.
"""

from .schema import PROVENANCE_SCHEMA_VERSION, validate_question, validate_seed

__all__ = ["PROVENANCE_SCHEMA_VERSION", "validate_question", "validate_seed"]
