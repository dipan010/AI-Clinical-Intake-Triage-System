#!/usr/bin/env bash
set -euo pipefail

echo "Building SvasthyaSathi knowledge base..."
python -m src.knowledge.build_vectordb
echo "Knowledge base built successfully."
