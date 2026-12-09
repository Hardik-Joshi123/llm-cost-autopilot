"""Closed permission and role contracts for the application authority boundary."""

from enum import StrEnum
from typing import Literal

from llm_cost_router.core.exceptions import ApplicationError


class Permission(StrEnum):
    INFERENCE = "inference:execute"
    MODELS = "models:read"
    USAGE = "usage:read"
    OWN_REQUEST = "request:read_own"
    QUALITY = "quality:read"
    BUDGET_READ = "budget:read"
    BUDGET_MANAGE = "budget:manage"
    RECONCILE = "budget:reconcile"
    FEEDBACK = "feedback:submit"
    FEEDBACK_READ = "feedback:read"
    LEARNING = "learning:read"
    POLICY_READ = "policy:read"
    POLICY_REGISTER = "policy:register"
    POLICY_APPROVE = "policy:approve"
    POLICY_ACTIVATE = "policy:activate"
    POLICY_ROLLBACK = "policy:rollback"
    EXPERIMENT_READ = "experiment:read"
    EXPERIMENT_MANAGE = "experiment:manage"
    KEY_READ = "credentials:read"
    KEY_CREATE = "credentials:create"
    KEY_REVOKE = "credentials:revoke"
    MEMBER_READ = "members:read"
    MEMBER_MANAGE = "members:manage"
    PROJECT_READ = "projects:read"
    PROJECT_MANAGE = "projects:manage"
    ORGANIZATION = "organization:manage"
    AUDIT_READ = "audit:read"


Role = Literal["owner", "administrator", "developer", "viewer", "service"]
ProjectAssignment = Literal["administrator", "developer", "viewer", "service"]
P = Permission
ORG_ONLY = frozenset({P.MEMBER_READ, P.MEMBER_MANAGE, P.PROJECT_MANAGE, P.ORGANIZATION})
READ_ONLY = frozenset({P.MODELS, P.PROJECT_READ, P.USAGE, P.BUDGET_READ, P.POLICY_READ, P.EXPERIMENT_READ})
ROLES: dict[str, frozenset[Permission]] = {
    "owner": frozenset(Permission),
    "administrator": frozenset(p for p in Permission if p not in
                               {P.ORGANIZATION, P.POLICY_APPROVE, P.POLICY_ACTIVATE, P.POLICY_ROLLBACK}),
    "developer": frozenset({P.INFERENCE, P.MODELS, P.OWN_REQUEST, P.FEEDBACK, P.PROJECT_READ}),
    "viewer": READ_ONLY,
    "service": frozenset({P.INFERENCE, P.MODELS}),
}


class AuthenticationRequired(ApplicationError):
    http_status = 401
    error_code = "AUTHENTICATION_REQUIRED"
    title = "Authentication Required"
    default_client_detail = "A valid platform credential is required."

    def __init__(self) -> None:
        super().__init__("Platform credential unavailable or inactive.")


class AccessDenied(ApplicationError):
    http_status = 403
    error_code = "ACCESS_DENIED"
    title = "Access Denied"
    default_client_detail = "This operation is unavailable to the authenticated principal."

    def __init__(self) -> None:
        super().__init__("Platform authority does not permit the operation.")


class OwnedResourceUnavailable(ApplicationError):
    http_status = 404
    error_code = "RESOURCE_NOT_FOUND"
    title = "Resource Not Found"
    default_client_detail = "The requested resource is unavailable."

    def __init__(self) -> None:
        super().__init__("Resource unavailable in the verified scope.")


class IdentityUnavailable(ApplicationError):
    http_status = 503
    error_code = "IDENTITY_UNAVAILABLE"
    title = "Identity Service Unavailable"
    default_client_detail = "Platform authorization is temporarily unavailable."

    def __init__(self) -> None:
        super().__init__("Identity storage is unavailable.")
