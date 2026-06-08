import os
from pathlib import Path
from typing import Any, Callable

import yaml
from dotenv import load_dotenv


def _cast_int(value: str) -> int:
    return int(value)


def _set_nested(config: dict, path: tuple[str, ...], value: Any) -> None:
    current = config
    for key in path[:-1]:
        current = current.get(key, {})
        if not isinstance(current, dict):
            return
    if path[-1] in current:
        current[path[-1]] = value


def _apply_env(config: dict, env_name: str, targets: list[tuple[str, ...]], cast: Callable[[str], Any] = str) -> None:
    env_value = os.getenv(env_name)
    if env_value is None or env_value == "":
        return
    value = cast(env_value)
    for target in targets:
        _set_nested(config, target, value)


def inject_env_vars(config: dict) -> dict:
    """Override sensitive leaf keys when same-name environment variables exist."""
    env_override_keys = {
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "GLM_Authorization",
        "SILICONFLOW_API_KEY",
    }
    for key, value in config.items():
        if isinstance(value, dict):
            inject_env_vars(value)
        elif key in env_override_keys:
            env_value = os.getenv(key)
            if env_value:
                config[key] = env_value
    return config


def apply_named_env_overrides(config: dict) -> dict:
    """Override local runtime settings that are better kept outside config.yaml."""
    _apply_env(
        config,
        "QDRANT_HOST",
        [
            ("insert", "math_rag_system", "Database", "host"),
            ("insert", "baseline", "Database", "host"),
            ("insert", "no_fix", "Database", "host"),
            ("retriever", "Database", "host"),
        ],
    )
    _apply_env(
        config,
        "QDRANT_PORT",
        [
            ("insert", "math_rag_system", "Database", "port"),
            ("insert", "baseline", "Database", "port"),
            ("insert", "no_fix", "Database", "port"),
            ("retriever", "Database", "port"),
        ],
        _cast_int,
    )
    _apply_env(
        config,
        "EMBEDDING_MODEL_PATH",
        [
            ("chunked", "embedding_model", "model_path"),
            ("insert", "math_rag_system", "embedding_model", "model_path"),
            ("insert", "baseline", "embedding_model", "model_path"),
            ("insert", "no_fix", "embedding_model", "model_path"),
            ("retriever", "embedding_model", "model_path"),
        ],
    )
    _apply_env(
        config,
        "EMBEDDING_DEVICE",
        [
            ("chunked", "embedding_model", "device"),
            ("insert", "math_rag_system", "embedding_model", "device"),
            ("insert", "baseline", "embedding_model", "device"),
            ("insert", "no_fix", "embedding_model", "device"),
            ("retriever", "embedding_model", "device"),
        ],
    )
    _apply_env(config, "RERANK_URL", [("retriever", "rerank_model", "url")])
    _apply_env(config, "RERANK_MODEL_NAME", [("retriever", "rerank_model", "model_name")])
    _apply_env(config, "GENERATOR_MODEL_NAME", [("generator", "model_name")])
    _apply_env(config, "GENERATOR_BASE_URL", [("generator", "base_url")])
    _apply_env(config, "GENERATOR_API_KEY", [("generator", "api_key")])
    _apply_env(config, "DEEPSEEK_BASE_URL", [("fix", "DeepSeek", "url"), ("test", "judgement_model", "DeepSeek", "url")])
    _apply_env(config, "OPENAI_JUDGE_URL", [("test", "judgement_model", "OpenAI", "url")])
    _apply_env(config, "OPENAI_JUDGE_MODEL", [("test", "judgement_model", "OpenAI", "model")])
    _apply_env(config, "GLM_URL", [("test", "judgement_model", "GLM", "url")])
    _apply_env(config, "GLM_MODEL", [("test", "judgement_model", "GLM", "model")])
    return config


def load_config() -> dict:
    base_dir = Path(__file__).resolve().parent.parent.parent
    config_path = base_dir / "configs" / "config.yaml"
    env_path = base_dir / ".env"

    if env_path.exists():
        load_dotenv(env_path)

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config = inject_env_vars(config)
    config = apply_named_env_overrides(config)
    return config
