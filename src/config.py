"""Configuration settings for the ReAct agent and its tools."""

# Search Tool configuration
SEARCH_MAX_RESULTS: int = 3
SEARCH_TIMEOUT: float = 10.0
SEARCH_MAX_QUERY_LENGTH: int = 500
SEARCH_MAX_RETRIES: int = 2
SEARCH_RETRY_DELAY: float = 1.0
SEARCH_BACKEND: str = "auto"