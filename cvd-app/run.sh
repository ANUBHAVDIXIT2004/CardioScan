#!/bin/sh
pip install -r backend/requirements.txt
uvicorn app:app --app-dir backend
