#!/bin/sh
DIR="$(cd "$(dirname "$0")" && pwd)"
"$DIR/.venv/bin/python" -m uvicorn app:app --reload --port 8000
