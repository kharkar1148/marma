class MarmaError(Exception):
    """Base class for marma errors."""


class ConfigurationError(MarmaError):
    """Raised when required configuration is missing or invalid."""
