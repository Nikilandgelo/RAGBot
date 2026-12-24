from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    FOLDER_ID: str
    LLM_MODEL_NAME: str

    API_KEY_ID: str
    API_KEY: str

    APP_PORT: int
    DEBUG: bool

    HF_TOKEN: str

    S3_BUCKET: str
    S3_REGION: str
    S3_ACCESS_KEY: str
    S3_SECRET_KEY: str

settings = Settings()
