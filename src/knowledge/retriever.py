"""Knowledge retriever — searches the ChromaDB vector store for medicines, interactions, and ICPC-2 codes."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class KnowledgeRetriever:
    """Retrieves medical knowledge from the ChromaDB vector store."""

    def __init__(self, db_path: str | None = None) -> None:
        self._client = None
        self._medicines = None
        self._icpc2 = None
        self._available = False

        if db_path is None:
            from src.config import settings
            db_path = settings.chroma_path

        try:
            import chromadb
            self._client = chromadb.PersistentClient(path=db_path)
            try:
                self._medicines = self._client.get_collection("medicines")
            except Exception:
                logger.warning("Medicines collection not found in ChromaDB")
            try:
                self._icpc2 = self._client.get_collection("icpc2")
            except Exception:
                logger.warning("ICPC-2 collection not found in ChromaDB")
            self._available = self._medicines is not None or self._icpc2 is not None
        except ImportError:
            logger.warning("chromadb not installed — KnowledgeRetriever unavailable")
        except Exception as e:
            logger.warning(f"Failed to connect to ChromaDB: {e}")

    @property
    def is_available(self) -> bool:
        return self._available

    def search_medicines(self, query: str, top_k: int = 5) -> list[dict]:
        """Search the medicines collection by query string."""
        if not self._medicines:
            return []
        try:
            results = self._medicines.query(query_texts=[query], n_results=top_k)
            return self._format_results(results)
        except Exception as e:
            logger.error(f"Medicine search error: {e}")
            return []

    def search_interactions(self, drug1: str, drug2: str) -> list[dict]:
        """Find known interactions between two drugs."""
        if not self._medicines:
            return []

        interactions: list[dict] = []
        try:
            # Search for each drug and check for interaction mentions
            for drug in [drug1, drug2]:
                results = self._medicines.query(query_texts=[drug], n_results=3)
                for doc_list in results.get("documents", []):
                    for doc in doc_list:
                        doc_lower = doc.lower()
                        other_drug = drug2 if drug == drug1 else drug1
                        if other_drug.lower() in doc_lower:
                            # Extract the interaction line
                            for line in doc.split("\n"):
                                if other_drug.lower() in line.lower() and "interaction" in line.lower():
                                    interactions.append({
                                        "drug1": drug1,
                                        "drug2": drug2,
                                        "description": line.strip(),
                                        "source": "knowledge_base",
                                    })
                                    break
                            else:
                                interactions.append({
                                    "drug1": drug1,
                                    "drug2": drug2,
                                    "description": f"Potential interaction found between {drug1} and {drug2}",
                                    "source": "knowledge_base",
                                })
        except Exception as e:
            logger.error(f"Interaction search error: {e}")
        return interactions

    def get_icpc2_code(self, description: str) -> dict | None:
        """Find the best matching ICPC-2 code for a clinical description."""
        if not self._icpc2:
            return None
        try:
            results = self._icpc2.query(query_texts=[description], n_results=1)
            formatted = self._format_results(results)
            if formatted:
                return formatted[0]
        except Exception as e:
            logger.error(f"ICPC-2 lookup error: {e}")
        return None

    def search_guidelines(self, condition: str) -> list[dict]:
        """Retrieve treatment guidelines for a condition (from medicine indications)."""
        if not self._medicines:
            return []
        try:
            results = self._medicines.query(query_texts=[condition], n_results=5)
            return self._format_results(results)
        except Exception as e:
            logger.error(f"Guidelines search error: {e}")
            return []

    def _format_results(self, results: dict[str, Any]) -> list[dict]:
        """Format ChromaDB query results into a list of dicts."""
        formatted: list[dict] = []
        if not results:
            return formatted

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for i, doc_id in enumerate(ids):
            entry = {
                "id": doc_id,
                "text": documents[i] if i < len(documents) else "",
                "metadata": metadatas[i] if i < len(metadatas) else {},
                "score": 1.0 - (distances[i] if i < len(distances) else 1.0),
            }
            formatted.append(entry)
        return formatted
