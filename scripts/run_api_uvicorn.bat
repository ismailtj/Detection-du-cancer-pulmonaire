@echo off
REM Lance l'API FastAPI via uvicorn
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
