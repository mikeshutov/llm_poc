from dataclasses import dataclass


@dataclass(frozen=True)
class SmokeRequest:
    message: str = "Temporal smoke test completed"
    delay_seconds: float = 0


@dataclass(frozen=True)
class SmokeResult:
    message: str
    database: str
