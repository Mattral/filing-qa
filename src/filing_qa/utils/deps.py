"""Fail at construction when a configured component's package is missing.

Rule: a feature disabled in config is fine; a feature that is configured but whose
package is not installed must stop startup with a clear message. Logging a warning and
carrying on (falling back, skipping, returning nothing) hides the problem.
"""

from __future__ import annotations

import importlib

from filing_qa.utils.exceptions import ConfigurationError


def require_package(module: str, feature: str, install: str, config_key: str) -> None:
    """Raise ConfigurationError if ``module`` cannot be imported.

    ``feature`` names what was configured, e.g. "Vector store provider 'qdrant'".
    """
    try:
        importlib.import_module(module)
    except ImportError as exc:
        raise ConfigurationError(
            f"{feature} needs the '{module}' package, which is not installed. "
            f"Install it with: {install}",
            config_key=config_key,
        ) from exc
