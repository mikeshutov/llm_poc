from dataclasses import dataclass
import os
from pathlib import Path
import socket

from dotenv import load_dotenv


@dataclass(frozen=True)
class TemporalSettings:
    address: str
    namespace: str
    task_queue: str
    database_url: str
    identity: str


def load_settings() -> TemporalSettings:
    load_dotenv(Path(__file__).resolve().parents[3] / ".env", override=False)
    return TemporalSettings(
        address=os.getenv("TEMPORAL_ADDRESS", "localhost:7233"),
        namespace=os.getenv("TEMPORAL_NAMESPACE", "llm-poc"),
        task_queue=os.getenv("TEMPORAL_TASK_QUEUE", "agent-runtime"),
        database_url=os.getenv("DATABASE_URL", "postgresql://app:app@localhost:5432/products"),
        identity=f"agent-runtime@{socket.gethostname()}",
    )
