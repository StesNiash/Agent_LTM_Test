import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    openrouter_api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    memory_threshold: float = float(os.getenv("MEMORY_THRESHOLD", "0.65"))
    max_steps: int = int(os.getenv("MAX_STEPS", "20"))
    chroma_path: str = os.getenv("CHROMA_PATH", "./chroma_data")


config = Config()
