"""Central configuration constants for the ReAct agent and all tools.

All operational limits, timeouts, and defaults are defined here so tools and
the controller never hardcode magic numbers.
"""

# Search Tool configuration (validated by src/tools/search.py)
SEARCH_MAX_RESULTS: int = 3          # Default maximum results returned per search
SEARCH_TIMEOUT: float = 10.0         # Per-request timeout (seconds) passed to DDGS
SEARCH_MAX_QUERY_LENGTH: int = 500   # Maximum accepted query length in characters
SEARCH_MAX_RETRIES: int = 2          # Additional retry attempts on transient errors
SEARCH_RETRY_DELAY: float = 1.0      # Initial exponential backoff delay (seconds)
SEARCH_MAX_RETRY_DELAY: float = 30.0 # Maximum clamped retry delay (seconds)
SEARCH_BACKEND: str = "auto"         # ddgs text backend ("auto" enables fallback)

# ReAct Controller configuration (used by src/agent.py and src/trace_logger.py)
AGENT_MAX_STEPS: int = 8             # Hard step limit preventing infinite loops
AGENT_DEFAULT_MODEL: str = "llama3"  # Default Ollama model name
AGENT_TEMPERATURE: float = 0.0       # Deterministic sampling temperature
AGENT_PAGE_MAX_CHARS: int = 3000     # Default page character budget
AGENT_TRACE_DIR: str = "traces"      # Output directory for JSON execution traces
AGENT_STOP_SEQUENCES: tuple[str, ...] = ("Observation:",)  # Stop sequences for LLM calls
AGENT_OLLAMA_NUM_CTX: int = 8192     # Default context window passed to Ollama
OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"  # Default OpenRouter API base URL
OPENROUTER_DEFAULT_MODEL: str = "nvidia/nemotron-3.5-lightning:free"  # Default OpenRouter model slug
OPENROUTER_TIMEOUT: float = 120.0    # Default OpenRouter request timeout (seconds)

# Read Tool configuration (validated by src/tools/read.py)
READ_TIMEOUT: float = 10.0                 # Connect and read timeout (seconds)
READ_MAX_CONTENT_LENGTH: int = 3000        # Maximum extracted text length (chars)
READ_MAX_RESPONSE_BYTES: int = 2_000_000   # Maximum downloaded body size (bytes)
READ_MAX_REDIRECTS: int = 5                # Maximum validated HTTP redirect hops
READ_MAX_URL_LENGTH: int = 2048            # Maximum accepted URL length (chars)
READ_ALLOWED_PORTS: tuple[int, ...] = (80, 443)  # Permitted HTTP/HTTPS ports
READ_USER_AGENT: str = "ReAct-Agent-TWR/1.0"     # User-Agent header for requests

# Calculator Tool configuration (validated by src/tools/calc.py)
CALC_MAX_EXPRESSION_LENGTH: int = 200  # Maximum expression length (chars)
CALC_MAX_AST_NODES: int = 100          # Maximum AST nodes to prevent CPU DoS
CALC_MAX_AST_DEPTH: int = 20           # Maximum AST nesting depth
CALC_MAX_ABS_VALUE: float = 1e15       # Maximum magnitude for literals & results
CALC_MAX_EXPONENT: float = 1000.0      # Maximum exponent magnitude for **

# Vector Memory configuration (used by src/memory.py, src/agent.py, and src/main.py)
MEMORY_DB_PATH: str = "memory/queries.db"  # Default SQLite vector store path
MEMORY_EMBED_MODEL: str = ""               # Optional Ollama embedding model override
MEMORY_TOP_K: int = 2                      # Maximum retrieved past queries per run
MEMORY_MIN_SCORE: float = 0.55             # Minimum cosine similarity for dense embeddings
MEMORY_LEXICAL_MIN_SCORE: float = 0.30     # Minimum cosine similarity for lexical fallback
MEMORY_MAX_CONTEXT_CHARS: int = 600        # Character budget for injected memory block
MEMORY_MAX_CANDIDATES: int = 1000          # Maximum candidate rows scanned per search
