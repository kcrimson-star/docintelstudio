"""Application configuration and schema registry settings."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM settings
    doc_intel_llm_provider: str = Field(default="auto", alias="DOC_INTEL_LLM_PROVIDER")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="qwen2.5vl:7b", alias="OLLAMA_MODEL")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model: str = Field(default="qwen/qwen3.8-27b", alias="GROQ_MODEL")
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1", alias="GROQ_BASE_URL")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(default="claude-sonnet-4-20250514", alias="ANTHROPIC_MODEL")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")

    # Storage & vector store
    doc_intel_data_dir: Path = Field(default=Path("data"), alias="DOC_INTEL_DATA_DIR")
    doc_intel_db_path: Path = Field(default=Path("data/doc_intel.db"), alias="DOC_INTEL_DB_PATH")
    doc_intel_upload_dir: Path = Field(default=Path("data/uploads"), alias="DOC_INTEL_UPLOAD_DIR")
    doc_intel_vector_backend: str = Field(default="sqlite_vec", alias="DOC_INTEL_VECTOR_BACKEND")

    # Pipeline thresholds & guardrails
    doc_intel_max_pages: int = Field(default=100, alias="DOC_INTEL_MAX_PAGES")
    doc_intel_max_retries: int = Field(default=3, alias="DOC_INTEL_MAX_RETRIES")
    doc_intel_low_confidence_threshold: float = Field(
        default=0.75, alias="DOC_INTEL_LOW_CONFIDENCE_THRESHOLD"
    )
    doc_intel_min_image_blur_variance: float = Field(
        default=15.0, alias="DOC_INTEL_MIN_IMAGE_BLUR_VARIANCE"
    )
    doc_intel_enable_docling: bool = Field(default=True, alias="DOC_INTEL_ENABLE_DOCLING")
    doc_intel_enable_camelot: bool = Field(default=True, alias="DOC_INTEL_ENABLE_CAMELOT")

    # Server & UI
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    doc_intel_api_url: str = Field(default="http://localhost:8000", alias="DOC_INTEL_API_URL")

    # Dynamic Schema Registry Configuration:
    # Adding a new document type only requires creating a schema file under app/schemas/
    # and registering "<doc_type>": "app.schemas.<module>:<ClassName>" here (or via env).
    schema_registry_modules: Dict[str, str] = Field(
        default_factory=lambda: {
            "invoice": "app.schemas.invoice:InvoiceSchema",
            "purchase_order": "app.schemas.purchase_order:PurchaseOrderSchema",
            "contract": "app.schemas.contract:ContractSchema",
            "kyc_form": "app.schemas.kyc_form:KYCFormSchema",
            "bank_statement": "app.schemas.bank_statement:BankStatementSchema",
            "loan_application": "app.schemas.loan_application:LoanApplicationSchema",
        }
    )

    supported_extensions: List[str] = Field(
        default_factory=lambda: [".pdf", ".png", ".jpg", ".jpeg", ".docx"]
    )

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        self.doc_intel_data_dir.mkdir(parents=True, exist_ok=True)
        self.doc_intel_upload_dir.mkdir(parents=True, exist_ok=True)
        self.doc_intel_db_path.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
