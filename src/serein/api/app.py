from fastapi import FastAPI

from serein.api.routes import make_router


def create_app(repository, access, predictor, versions=None, workflow=None):
    """Create a standalone comparison app with explicitly injected dependencies."""
    app = FastAPI(title="Serein comparison")
    app.include_router(make_router(repository, access, predictor, versions or {}, workflow))
    return app
