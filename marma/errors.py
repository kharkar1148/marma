class MarmaError(Exception):
    """Base class for marma errors."""


class ConfigurationError(MarmaError):
    """Raised when required configuration is missing or invalid."""


class DocumentTokenLimitExceeded(MarmaError):
    """Raised when document processing reaches its configured token budget."""


class PDFWorkersBusy(MarmaError):
    """Raised when all PDF extraction workers are occupied."""
