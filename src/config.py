"""Configuration settings for the ReAct agent and its tools."""

# Search Tool configuration
SEARCH_MAX_RESULTS: int = 3
SEARCH_TIMEOUT: float = 10.0
SEARCH_MAX_QUERY_LENGTH: int = 500
SEARCH_MAX_RETRIES: int = 2
SEARCH_RETRY_DELAY: float = 1.0
SEARCH_BACKEND: str = "auto"

# ReAct Controller configuration
AGENT_MAX_STEPS: int = 8
AGENT_DEFAULT_MODEL: str = "llama3"
AGENT_TEMPERATURE: float = 0.0
AGENT_PAGE_MAX_CHARS: int = 3000
AGENT_TRACE_DIR: str = "traces"

# Read Tool configuration
READ_TIMEOUT: float = 10.0
READ_MAX_CONTENT_LENGTH: int = 3000
READ_MAX_RESPONSE_BYTES: int = 2_000_000
READ_MAX_REDIRECTS: int = 5
READ_MAX_URL_LENGTH: int = 2048
READ_ALLOWED_PORTS: tuple[int, ...] = (80, 443)
READ_USER_AGENT: str = "ReAct-Agent-TWR/1.0"

# Calculator Tool configuration
CALC_MAX_EXPRESSION_LENGTH: int = 200
CALC_MAX_AST_NODES: int = 100
CALC_MAX_AST_DEPTH: int = 20
CALC_MAX_ABS_VALUE: float = 1e15
CALC_MAX_EXPONENT: float = 1000.0
