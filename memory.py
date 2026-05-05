"""
ChromaDB-backed conversation memory.
Stores and retrieves message history per thread_id.
"""

import os
import chromadb
from chromadb.config import Settings
from datetime import datetime


class ChromaMemory:
    """Persistent conversation memory using ChromaDB.

    Each thread_id gets its own collection.
    Messages are stored with timestamp metadata.
    """

    def __init__(self, persist_dir: str = None):
        persist_dir = persist_dir or os.path.expanduser("~/.chromadb/planning-memory")
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self._collections: dict[str, chromadb.Collection] = {}

    def _get_collection(self, thread_id: str) -> chromadb.Collection:
        """Lazily get or create a collection for a thread_id."""
        if thread_id not in self._collections:
            safe_name = f"thread_{abs(hash(thread_id)) % (10**12)}"
            self._collections[thread_id] = self.client.get_or_create_collection(
                name=safe_name,
                metadata={"thread_id": thread_id},
            )
        return self._collections[thread_id]

    def add_messages(self, thread_id: str, messages: list[dict]):
        """Add messages to a thread's history.

        Args:
            thread_id: Unique conversation thread identifier
            messages: List of {"role": str, "content": str} dicts
        """
        collection = self._get_collection(thread_id)
        ids, documents, metadatas = [], [], []

        for i, msg in enumerate(messages):
            msg_id = f"{thread_id}_{datetime.now().timestamp():.0f}_{i}"
            ids.append(msg_id)
            documents.append(f"{msg['role']}: {msg['content']}")
            metadatas.append({
                "role": msg["role"],
                "timestamp": datetime.now().isoformat(),
            })

        if ids:
            collection.add(ids=ids, documents=documents, metadatas=metadatas)

    def get_history(self, thread_id: str, limit: int = 20) -> list[dict]:
        """Retrieve message history for a thread.

        Returns list of {"role": str, "content": str} dicts, oldest first.
        """
        collection = self._get_collection(thread_id)
        try:
            results = collection.get(limit=limit, include=["documents", "metadatas"])
        except Exception:
            return []

        messages = []
        for doc, meta in zip(results["documents"], results["metadatas"]):
            if ": " in doc:
                role, content = doc.split(": ", 1)
                messages.append({"role": meta.get("role", role), "content": content})
            else:
                messages.append({"role": meta.get("role", "unknown"), "content": doc})
        return messages

    def clear(self, thread_id: str):
        """Delete all messages for a thread."""
        collection = self._get_collection(thread_id)
        all_items = collection.get()
        if all_items.get("ids"):
            collection.delete(ids=all_items["ids"])

    def count(self, thread_id: str) -> int:
        """Return number of messages stored for a thread."""
        collection = self._get_collection(thread_id)
        return collection.count()
