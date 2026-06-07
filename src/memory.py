from datetime import datetime, timezone
import uuid
import chromadb
from chromadb.config import Settings
from src.config import config


class MemoryStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=config.chroma_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name="agent_memory",
            metadata={"hnsw:space": "cosine"},
        )

    def save(self, content: str, importance: float = 5.0) -> str:
        mem_id = str(uuid.uuid4())
        self.collection.add(
            ids=[mem_id],
            documents=[content],
            metadatas=[{
                "importance": importance,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }],
        )
        return mem_id

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        if not results["ids"][0]:
            return []
        memories = []
        for i, doc_id in enumerate(results["ids"][0]):
            similarity = 1 - (results["distances"][0][i] if results["distances"] else 0)
            memories.append({
                "id": doc_id,
                "content": results["documents"][0][i],
                "similarity": similarity,
                "importance": results["metadatas"][0][i].get("importance", 5.0),
            })
        return memories

    def gate(self, context: str) -> list[dict]:
        memories = self.search(context, top_k=5)
        relevant = [m for m in memories if m["similarity"] >= config.memory_threshold]
        relevant.sort(
            key=lambda m: m["similarity"] * (m["importance"] / 10.0),
            reverse=True,
        )
        return relevant[:3]

    def count(self) -> int:
        return self.collection.count()
