"""Dynamic schema registry loading Pydantic models from configuration."""

from __future__ import annotations

import importlib
from typing import Dict, List, Type

from app.config import settings
from app.schemas.base import BaseDocumentSchema


class SchemaRegistry:
    """Registry mapping document type names to BaseDocumentSchema subclasses."""

    def __init__(self, module_map: Dict[str, str] | None = None) -> None:
        self._schemas: Dict[str, Type[BaseDocumentSchema]] = {}
        self.reload(module_map or settings.schema_registry_modules)

    def reload(self, module_map: Dict[str, str]) -> None:
        """Load all configured schemas dynamically from 'module.path:ClassName' strings."""
        self._schemas.clear()
        for doc_type, target in module_map.items():
            module_path, class_name = target.split(":", 1)
            mod = importlib.import_module(module_path)
            cls = getattr(mod, class_name)
            if not issubclass(cls, BaseDocumentSchema):
                raise TypeError(f"{target} must inherit from BaseDocumentSchema.")
            self._schemas[doc_type] = cls

    def register(self, doc_type: str, schema_cls: Type[BaseDocumentSchema]) -> None:
        """Register or override a schema class dynamically at runtime."""
        if not issubclass(schema_cls, BaseDocumentSchema):
            raise TypeError(f"{schema_cls} must inherit from BaseDocumentSchema.")
        self._schemas[doc_type] = schema_cls

    def get(self, doc_type: str) -> Type[BaseDocumentSchema]:
        """Return the Pydantic schema class for a given document type."""
        if doc_type not in self._schemas:
            raise KeyError(
                f"Unknown document type '{doc_type}'. Registered types: {sorted(self._schemas.keys())}"
            )
        return self._schemas[doc_type]

    def has(self, doc_type: str) -> bool:
        """Return True if doc_type is registered."""
        return doc_type in self._schemas

    def list_types(self) -> List[str]:
        """Return sorted list of registered document type identifiers."""
        return sorted(self._schemas.keys())

    def list_metadata(self) -> List[Dict[str, object]]:
        """Return summary metadata and JSON schemas for all registered types."""
        return [self._schemas[k].schema_summary() for k in self.list_types()]


schema_registry = SchemaRegistry()
