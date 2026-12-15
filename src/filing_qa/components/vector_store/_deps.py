"""Fail at construction when a configured vector store's package is missing."""

from __future__ import annotations

from filing_qa.utils import deps


def require_package(module: str, provider: str, install: str) -> None:
    """Raise ConfigurationError if the vector store's client package is missing.

    A vector store that cannot import its client must not start: logging a warning
    and skipping writes silently loses every ingested vector.
    """
    deps.require_package(
        module, f"Vector store provider '{provider}'", install, "VECTOR_STORE_CONFIG__PROVIDER"
    )
