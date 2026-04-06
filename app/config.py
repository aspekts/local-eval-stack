from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    mlflow_tracking_uri: str = "http://localhost:5000"

    llama_cpp_host_gemma: str = "localhost"
    llama_cpp_port_gemma: int = 8080
    llama_cpp_host_llama: str = "localhost"
    llama_cpp_port_llama: int = 8081

    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_deployment: str = "gpt-4o"

    # Maps model IDs used in the OpenAI-compatible API to llama.cpp backends
    @property
    def model_backends(self) -> dict[str, str]:
        return {
            "gemma-4-e4b": f"http://{self.llama_cpp_host_gemma}:{self.llama_cpp_port_gemma}",
            "llama-3.2-3b": f"http://{self.llama_cpp_host_llama}:{self.llama_cpp_port_llama}",
        }

    class Config:
        env_file = ".env"


settings = Settings()
