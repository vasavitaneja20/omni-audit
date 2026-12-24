import pytest
from fastapi import FastAPI

from app.config import ConfigurationError, Settings
from app.main import app


def test_application_initializes_without_service_credentials() -> None:
    assert isinstance(app, FastAPI)
    assert app.title == "OmniAudit"


def test_gemini_credentials_are_validated_when_requested() -> None:
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        Settings().require_gemini_api_key()


def test_langfuse_credentials_are_validated_when_requested() -> None:
    with pytest.raises(ConfigurationError, match="LANGFUSE_PUBLIC_KEY"):
        Settings().require_langfuse_credentials()


def test_settings_representation_does_not_expose_secrets() -> None:
    settings = Settings(
        gemini_api_key="gemini-secret",
        langfuse_public_key="public-secret",
        langfuse_secret_key="langfuse-secret",
    )

    assert "secret" not in repr(settings)