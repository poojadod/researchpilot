"""The single-agent baseline, as `adk web` sees it: a second app next to researchpilot.

`adk web agents` lists both folders, so the same question can be asked of each.
"""

from . import agent  # noqa: F401 - adk web finds root_agent through this import
