"""FastAPI application entry point."""

from fastapi import FastAPI

from app.config import settings


app = FastAPI(title=settings.app_name)
