#!/bin/bash
# Activate virtual environment
source venv/bin/activate

# Run FastAPI with Uvicorn
# Reload is useful for development
PYTHONPATH=. uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
