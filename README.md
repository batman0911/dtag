cp .env.example .env                                    # fill in DB, LLM_API_KEY, API_TOKENS
uv run python main.py                                   # API on :8000
PYTHONPATH=src uv run streamlit run ui/app.py           # UI
