from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    service_name: str = "llm-agents"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    public_base_url: str = "http://localhost:8000"
    debug: bool = True
    max_licq_concurrent_transcriptions: int = 1
    max_fifo_concurrent_transcriptions: int = 1
    postgresql_host: str = "postgresql"   # direct to primary
    pgbouncer_host: str = "pgbouncer"     # pooled via PgBouncer
    postgresql_port: str = "5432"
    postgresql_db_name: str = "llm-agents"
    postgresql_user: str = "cluster_user"
    postgresql_password: str = ""
    db_pool_size: int = 2
    db_max_overflow: int = 3
    environment: str = "default"
    otel_endpoint: str = "http://localhost:4317"
    crw_base: str = "http://localhost:3000"
    embedding_model_url: str = "http://localhost:8093"
    reranker_model_url: str = "http://localhost:8092"

    # rediss://default:<password>@<XXXXXX>.stackhero-network.com:<PORT_TLS>

    # local llama-server (OpenAI-compatible)
    llm_base_url: str = "http://localhost:18020/v1"
    llm_model: str = "qwen3.8-27b"
    llm_api_key: str = "local"

    transcription_image_max_dim: int = 1536

    valkey_service_host: str = "http://localhost"
    valkey_service_port: int = 6379

    garage_endpoint: str = "http://localhost:3900"
    garage_secret_key: str = "secretKey"
    garage_access_key: str = "accessKey"
    
    enable_utils_router: bool = False

    keycloak_base_url: str = "http://localhost:8070"       # public: issuer + Swagger token URL
    keycloak_internal_url: str = "http://localhost:8070"   # in-cluster: JWKS fetch only (no ingress hairpin)
    keycloak_realm: str = "homelab"
    keycloak_client_id: str = "swagger"

    @property
    def keycloak_issuer(self) -> str:
        return f"{self.keycloak_base_url}/realms/{self.keycloak_realm}"

    @property
    def keycloak_jwks_url(self) -> str:
        return f"{self.keycloak_internal_url}/realms/{self.keycloak_realm}/protocol/openid-connect/certs"

    @property
    def keycloak_token_url(self) -> str:
        return f"{self.keycloak_issuer}/protocol/openid-connect/token"


    @property
    def postgresql_url(self) -> str:   # direct to primary — sync driver
        return (f"postgresql://{self.postgresql_user}:{self.postgresql_password}@"
                f"{self.postgresql_host}:{self.postgresql_port}/{self.postgresql_db_name}")

    @property
    def pgbouncer_url(self) -> str:    # pooled via PgBouncer — async driver
        return (f"postgresql+asyncpg://{self.postgresql_user}:{self.postgresql_password}@"
                f"{self.pgbouncer_host}:{self.postgresql_port}/{self.postgresql_db_name}")

    @property
    def valkey_url(self) -> str:
        # taskiq-redis wants redis://host:port; strip any http(s):// scheme on the host
        host = self.valkey_service_host.split("://", 1)[-1]
        return f"redis://{host}:{self.valkey_service_port}"


settings = Settings()
