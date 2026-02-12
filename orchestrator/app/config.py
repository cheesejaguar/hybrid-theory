from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Orchestrator
    orchestrator_port: int = 8000

    # vLLM backend URLs
    primary_model_url: str = "http://vllm-primary:8001/v1"
    subagent_model_url: str = "http://vllm-subagent:8002/v1"

    # Model names (must match --served-model-name in vLLM)
    primary_model_name: str = "gpt-oss-120b"
    subagent_model_name: str = "gpt-oss-20b"

    # Pipeline concurrency
    max_sub_tasks: int = 6

    # Timeouts (seconds)
    classify_timeout: float = 10
    decompose_timeout: float = 30
    sub_task_timeout: float = 30
    synthesize_timeout: float = 120

    # Client connection pools
    primary_pool_size: int = 10
    subagent_pool_size: int = 20

    # Startup: wait for vLLM backends
    backend_ready_timeout: float = 600  # 10 min max wait
    backend_ready_interval: float = 5  # poll every 5 sec

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
