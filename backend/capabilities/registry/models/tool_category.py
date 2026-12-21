from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ToolCategory:
    tools: list
    description: str
