"""Vercel ASGI entrypoint. Expose the same FastAPI service as the local launcher."""
from backend.main import app, initialize

# Some ASGI hosts omit lifespan events. Initialize once per warm instance.
initialize(app)
