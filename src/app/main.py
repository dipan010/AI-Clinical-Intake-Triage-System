"""FastAPI application for SvasthyaSathi clinical intake assistant."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.inference.gemma_engine import GemmaEngine
from src.inference.tool_definitions import ToolRegistry
from src.inference.tool_executor import ToolExecutor
from src.safety.confidence import ConfidenceScorer
from src.safety.guardrails import ClinicalSafetyGuard
from src.storage.database import init_db

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Global application state
app_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize all components on startup."""
    logger.info("Starting SvasthyaSathi...")

    # Initialize database
    await init_db()
    logger.info("Database initialized")

    # Initialize inference engine
    engine = GemmaEngine()
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    safety = ClinicalSafetyGuard()
    confidence = ConfidenceScorer()

    # Try to initialize knowledge retriever
    retriever = None
    try:
        from src.knowledge.retriever import KnowledgeRetriever
        retriever = KnowledgeRetriever()
        if retriever.is_available:
            executor = ToolExecutor(registry, retriever)
            logger.info("Knowledge retriever connected")
        else:
            logger.info("Knowledge retriever not available (no vector DB)")
    except Exception as e:
        logger.info(f"Knowledge retriever skipped: {e}")

    app_state["engine"] = engine
    app_state["registry"] = registry
    app_state["executor"] = executor
    app_state["safety"] = safety
    app_state["confidence"] = confidence
    app_state["retriever"] = retriever

    logger.info(f"SvasthyaSathi ready (mode: {engine.mode.value})")
    yield
    logger.info("SvasthyaSathi shutting down")


app = FastAPI(
    title="SvasthyaSathi",
    description="AI-powered clinical intake & triage assistant for rural Indian PHCs",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Templates
templates_dir = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))

# Import and include routes
from src.app.routes import router  # noqa: E402
app.include_router(router)
