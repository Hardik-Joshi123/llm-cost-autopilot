import pytest
from pydantic import ValidationError

from llm_cost_router import settings
from llm_cost_router.settings import Settings, get_settings, reload_settings

pytestmark = [pytest.mark.unit]


def test_default_settings_initialization():
    """Verify that default settings instantiate with expected default values and resolved paths."""
    cfg = Settings()
    assert cfg.app_name == "llm-cost-autopilot"
    assert cfg.environment == "development"
    assert cfg.debug is False
    assert cfg.api_host == "0.0.0.0"
    assert cfg.api_port == 8000
    assert cfg.classifier == "heuristic"
    assert cfg.default_tier == 1
    assert cfg.log_level == "INFO"
    assert cfg.provider_timeout_seconds == 30.0

    # Dynamic paths resolved relative to project root
    assert cfg.db_path == (cfg.project_root / "data" / "router.db").resolve()
    assert cfg.routing_config_path == (cfg.project_root / "config" / "routing.yaml").resolve()
    assert cfg.classifier_model_path == (cfg.project_root / "data" / "classifier_model.joblib").resolve()


def test_environment_variable_overrides(monkeypatch):
    """Verify that OS environment variables cleanly override default settings."""
    monkeypatch.setenv("APP_NAME", "custom-autopilot")
    monkeypatch.setenv("ENVIRONMENT", "staging")
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("API_PORT", "9000")
    monkeypatch.setenv("CLASSIFIER", "sklearn")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-custom-openai-key")

    cfg = Settings()
    assert cfg.app_name == "custom-autopilot"
    assert cfg.environment == "staging"
    assert cfg.debug is True
    assert cfg.api_port == 9000
    assert cfg.classifier == "sklearn"
    assert cfg.log_level == "DEBUG"
    assert cfg.get_secret_value("openai_api_key") == "sk-custom-openai-key"


def test_env_file_loading(tmp_path):
    """Verify that settings load values from a .env file."""
    env_file = tmp_path / "custom.env"
    env_file.write_text(
        "APP_NAME=file-loaded-app\n"
        "API_PORT=8080\n"
        "DEFAULT_TIER=2\n"
        "ANTHROPIC_API_KEY=sk-ant-test-from-file\n",
        encoding="utf-8",
    )

    cfg = Settings(_env_file=str(env_file))
    assert cfg.app_name == "file-loaded-app"
    assert cfg.api_port == 8080
    assert cfg.default_tier == 2
    assert cfg.get_secret_value("anthropic_api_key") == "sk-ant-test-from-file"


def test_invalid_environment_validation():
    """Verify that invalid environment values trigger descriptive ValidationErrors."""
    with pytest.raises(ValidationError) as exc_info:
        Settings(environment="invalid_tier")
    assert "Input should be 'development', 'testing', 'staging' or 'production'" in str(exc_info.value)

    with pytest.raises(ValidationError) as exc_info:
        Settings(api_port=70000)
    assert "Input should be less than or equal to 65535" in str(exc_info.value)

    with pytest.raises(ValidationError) as exc_info:
        Settings(default_tier=5)
    assert "Input should be less than or equal to 3" in str(exc_info.value)


def test_production_debug_security_constraint():
    """Verify that enabling debug mode in a production environment is blocked by validation."""
    with pytest.raises(ValidationError) as exc_info:
        Settings(environment="production", debug=True)
    assert "DEBUG mode must be disabled in production environment" in str(exc_info.value)


def test_production_postgres_password_security_constraint():
    """Verify that production environment requires a non-empty PostgreSQL password."""
    # Fails when password is not provided (defaults to None)
    with pytest.raises(ValidationError) as exc_info:
        Settings(environment="production", debug=False)
    assert "POSTGRES_PASSWORD must be configured and non-empty in production environment" in str(exc_info.value)

    # Fails when password is None explicitly
    with pytest.raises(ValidationError) as exc_info:
        Settings(environment="production", debug=False, postgres_password=None)
    assert "POSTGRES_PASSWORD must be configured and non-empty in production environment" in str(exc_info.value)

    # Fails when password is empty string
    with pytest.raises(ValidationError) as exc_info:
        Settings(environment="production", debug=False, postgres_password="")
    assert "POSTGRES_PASSWORD must be configured and non-empty in production environment" in str(exc_info.value)

    # Fails when password is blank whitespace
    with pytest.raises(ValidationError) as exc_info:
        Settings(environment="production", debug=False, postgres_password="   ")
    assert "POSTGRES_PASSWORD must be configured and non-empty in production environment" in str(exc_info.value)

    # Succeeds with valid non-empty password
    cfg = Settings(environment="production", debug=False, postgres_password="prod_secure_secret_456")
    assert cfg.get_secret_value("postgres_password") == "prod_secure_secret_456"

    # Non-production environments allow None
    dev_cfg = Settings(environment="development", postgres_password=None)
    assert dev_cfg.postgres_password is None


def test_missing_optional_provider_credentials():
    """Verify that unconfigured provider API keys safely default to None without crashing."""
    cfg = Settings(openai_api_key=None, anthropic_api_key=None, gemini_api_key=None)
    assert cfg.openai_api_key is None
    assert cfg.anthropic_api_key is None
    assert cfg.gemini_api_key is None
    assert cfg.get_secret_value("openai_api_key") is None


def test_secret_masking_and_representation():
    """Verify that SecretStr masks sensitive credentials from repr, str, and logs."""
    test_secret = "sk-super-secret-production-token-12345"
    cfg = Settings(openai_api_key=test_secret)

    # Secret must never appear in string or repr representations
    assert test_secret not in str(cfg)
    assert test_secret not in repr(cfg)
    assert test_secret not in str(cfg.openai_api_key)
    assert test_secret not in repr(cfg.openai_api_key)
    assert "**********" in str(cfg.openai_api_key)

    # Plain-text retrieval requires explicit method call
    assert cfg.get_secret_value("openai_api_key") == test_secret
    assert cfg.openai_api_key.get_secret_value() == test_secret


def test_environment_helper_properties():
    """Verify that environment helper properties reflect current environment correctly."""
    dev_cfg = Settings(environment="development")
    assert dev_cfg.is_development is True
    assert dev_cfg.is_testing is False
    assert dev_cfg.is_production is False

    test_cfg = Settings(environment="testing")
    assert test_cfg.is_development is False
    assert test_cfg.is_testing is True
    assert test_cfg.is_production is False

    prod_cfg = Settings(environment="production", debug=False, postgres_password="test_production_password")
    assert prod_cfg.is_development is False
    assert prod_cfg.is_testing is False
    assert prod_cfg.is_production is True


def test_backward_compatibility_module_exports(tmp_path):
    """Verify that existing module-level attributes on settings match get_settings(),
    while allowing monkeypatching from autouse test fixtures (such as isolated_db)."""
    cfg = get_settings()

    assert settings.PROJECT_ROOT == cfg.project_root
    assert settings.ROUTING_CONFIG_PATH == cfg.routing_config_path
    # DB_PATH was isolated to tmp_path by conftest.py
    assert settings.DB_PATH == tmp_path / "test_router.db"
    assert settings.CLASSIFIER_MODEL_PATH == cfg.classifier_model_path
    assert settings.CLASSIFIER == cfg.classifier
    assert settings.ENVIRONMENT == cfg.environment
    assert settings.DEBUG == cfg.debug
    assert settings.API_HOST == cfg.api_host
    assert settings.API_PORT == cfg.api_port
    assert settings.LOG_LEVEL == cfg.log_level
    assert settings.POSTGRES_HOST == cfg.postgres_host
    assert settings.POSTGRES_PORT == cfg.postgres_port
    assert settings.POSTGRES_DB == cfg.postgres_db
    assert settings.POSTGRES_USER == cfg.postgres_user
    assert settings.POSTGRES_CONNECT_TIMEOUT == cfg.postgres_connect_timeout


def test_reload_settings_helper(monkeypatch):
    """Verify that reload_settings synchronizes both the cached instance and module exports."""
    monkeypatch.setenv("APP_NAME", "reloaded-app")
    monkeypatch.setenv("API_PORT", "9999")

    reloaded = reload_settings()
    assert reloaded.app_name == "reloaded-app"
    assert reloaded.api_port == 9999
    assert settings.API_PORT == 9999

    # Clean reset
    monkeypatch.delenv("APP_NAME", raising=False)
    monkeypatch.delenv("API_PORT", raising=False)
    reload_settings()
