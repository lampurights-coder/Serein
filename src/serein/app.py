"""Wire HTTP routes and review recovery to one resident inference worker."""

import asyncio
from contextlib import asynccontextmanager
import sys
from fastapi import FastAPI
from starlette.middleware.trustedhost import TrustedHostMiddleware
from serein.settings import ROOT, paths

# This deployment keeps its Prometheus client outside the conda environment.
sys.path.insert(0, str(ROOT / "tools/deps"))

from serein.api import inspections, legacy, prices
from serein.api.guard import guard
from serein import telemetry
from serein.inference import worker
from serein.inspections import predict, assemble
from serein.integration import register
from serein.review import luna
from serein.storage import history


@asynccontextmanager
async def lifespan(app):
    try:
        app.state.gpu = await asyncio.get_running_loop().run_in_executor(worker.pool, worker.setup)
        yield
    finally:
        worker.pool.shutdown()


def create_app() -> FastAPI:
    paths.validate()
    app = FastAPI(title="Serein", version="1.0", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["192.168.10.10", "127.0.0.1", "localhost"])
    app.middleware("http")(guard)
    app.include_router(legacy.router, include_in_schema=False)
    app.include_router(inspections.router)
    app.include_router(prices.router)
    register(app, ROOT, worker, history, luna, predict, assemble, telemetry)
    return app


app = create_app()
