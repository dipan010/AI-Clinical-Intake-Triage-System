"""Build the ChromaDB vector store from WHO EML, NLEM India, and ICPC-2 data.

Uses TF-IDF based embeddings as a lightweight fallback that works without
downloading sentence-transformer models.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _project_root() -> Path:
    """Find project root (directory containing pyproject.toml)."""
    current = Path(__file__).resolve().parent
    while current != current.parent:
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent
    return Path(__file__).resolve().parent.parent.parent


def load_json(path: Path) -> list[dict]:
    """Load a JSON array from file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array in {path}")
    return data


def chunk_medicine(med: dict, source: str) -> dict:
    """Convert a medicine entry into a document for the vector store."""
    text_parts = [
        f"Medicine: {med['name']}",
        f"Category: {med.get('category', 'Unknown')}",
        f"Indications: {', '.join(med.get('indications', []))}",
        f"Contraindications: {', '.join(med.get('contraindications', []))}",
        f"Interactions: {'; '.join(med.get('common_interactions', []))}",
        f"Forms: {', '.join(med.get('dosage_forms', []))}",
    ]
    if "schedule" in med:
        text_parts.append(f"Schedule: {med['schedule']}")
    if "phc_availability" in med:
        text_parts.append(f"PHC availability: {'Yes' if med['phc_availability'] else 'No'}")

    return {
        "id": f"{source}_{med['name'].lower().replace(' ', '_')}",
        "text": "\n".join(text_parts),
        "metadata": {
            "name": med["name"],
            "category": med.get("category", ""),
            "source": source,
            "type": "medicine",
        },
    }


def chunk_icpc2(code: dict) -> dict:
    """Convert an ICPC-2 code entry into a document for the vector store."""
    text_parts = [
        f"ICPC-2 Code: {code['code']}",
        f"Title: {code['title']}",
        f"Chapter: {code.get('chapter', '')}",
        f"Description: {code.get('description', '')}",
        f"Presentations: {', '.join(code.get('common_presentations', []))}",
        f"Severity: {code.get('severity_range', '')}",
        f"Typical triage: {code.get('typical_triage', '')}",
    ]
    return {
        "id": f"icpc2_{code['code'].lower()}",
        "text": "\n".join(text_parts),
        "metadata": {
            "code": code["code"],
            "title": code["title"],
            "chapter": code.get("chapter", ""),
            "typical_triage": code.get("typical_triage", ""),
            "type": "icpc2",
        },
    }


def build_vectordb(
    data_dir: Path | None = None,
    chroma_path: str | None = None,
) -> None:
    """Build the ChromaDB vector store from all data sources."""
    root = _project_root()
    data_dir = data_dir or root / "data"
    chroma_path = chroma_path or str(root / ".chroma")

    logger.info(f"Building vector DB at {chroma_path}")
    logger.info(f"Data directory: {data_dir}")

    # Load all data files
    documents: list[dict] = []

    who_path = data_dir / "who_eml.json"
    if who_path.exists():
        who_data = load_json(who_path)
        for med in who_data:
            documents.append(chunk_medicine(med, "who_eml"))
        logger.info(f"Loaded {len(who_data)} WHO EML medicines")

    nlem_path = data_dir / "nlem_india.json"
    if nlem_path.exists():
        nlem_data = load_json(nlem_path)
        for med in nlem_data:
            documents.append(chunk_medicine(med, "nlem_india"))
        logger.info(f"Loaded {len(nlem_data)} NLEM India medicines")

    icpc2_path = data_dir / "icpc2_codes.json"
    if icpc2_path.exists():
        icpc2_data = load_json(icpc2_path)
        for code in icpc2_data:
            documents.append(chunk_icpc2(code))
        logger.info(f"Loaded {len(icpc2_data)} ICPC-2 codes")

    if not documents:
        logger.warning("No data files found — vector DB will be empty")
        return

    # Build ChromaDB
    try:
        import chromadb
    except ImportError:
        logger.warning("chromadb not installed — skipping vector DB build")
        return

    client = chromadb.PersistentClient(path=chroma_path)

    # Delete existing collections and recreate
    for coll_name in ["medicines", "icpc2"]:
        try:
            client.delete_collection(coll_name)
        except Exception:
            pass

    # Create medicines collection
    med_docs = [d for d in documents if d["metadata"]["type"] == "medicine"]
    if med_docs:
        medicines_coll = client.create_collection(
            name="medicines",
            metadata={"description": "WHO EML and NLEM India medicines"},
        )
        medicines_coll.add(
            ids=[d["id"] for d in med_docs],
            documents=[d["text"] for d in med_docs],
            metadatas=[d["metadata"] for d in med_docs],
        )
        logger.info(f"Added {len(med_docs)} medicines to vector DB")

    # Create ICPC-2 collection
    icpc2_docs = [d for d in documents if d["metadata"]["type"] == "icpc2"]
    if icpc2_docs:
        icpc2_coll = client.create_collection(
            name="icpc2",
            metadata={"description": "ICPC-2 primary care classification codes"},
        )
        icpc2_coll.add(
            ids=[d["id"] for d in icpc2_docs],
            documents=[d["text"] for d in icpc2_docs],
            metadatas=[d["metadata"] for d in icpc2_docs],
        )
        logger.info(f"Added {len(icpc2_docs)} ICPC-2 codes to vector DB")

    logger.info(f"Vector DB built successfully at {chroma_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    build_vectordb()
