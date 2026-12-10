"""Authentication service and FastAPI dependency providers."""

from backend.service.auth.dependencies import get_current_user
from backend.service.auth.service import AuthService

__all__ = ["AuthService", "get_current_user"]
