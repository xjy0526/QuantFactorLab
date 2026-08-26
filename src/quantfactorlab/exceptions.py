"""Project-specific exceptions for data and research pipeline failures."""


class QuantFactorLabError(Exception):
    """Base exception for recoverable QuantFactorLab errors."""


class DataSchemaError(QuantFactorLabError, ValueError):
    """Raised when an input dataset violates the canonical field contract."""


class DataQualityError(QuantFactorLabError, ValueError):
    """Raised when observed data quality cannot support the requested run."""


class AmbiguousFieldError(DataSchemaError):
    """Raised when multiple source columns match one canonical field."""


class DataReadError(QuantFactorLabError, OSError):
    """Raised when a supported data file cannot be read or decoded."""

    def __init__(self, file_path: object, field_name: str, reason: object) -> None:
        self.file_path = str(file_path)
        self.field_name = field_name
        self.reason = str(reason)
        super().__init__(f"读取数据失败: file={self.file_path}, field={self.field_name}, reason={self.reason}")


class InsufficientSampleError(QuantFactorLabError, ValueError):
    """Raised when a cross section cannot support the requested analysis."""


class ConfigurationError(QuantFactorLabError, ValueError):
    """Raised when configuration values cannot be loaded or validated."""


class FactorCalculationError(QuantFactorLabError, ValueError):
    """Raised when a factor cannot be computed from its declared inputs."""


class SignalAlignmentError(QuantFactorLabError, ValueError):
    """Raised when factor, signal, and return dates cannot be aligned safely."""


class BacktestConfigurationError(QuantFactorLabError, ValueError):
    """Raised when portfolio construction assumptions are invalid."""


class ModelTrainingError(QuantFactorLabError, ValueError):
    """Raised when leakage-safe model fitting cannot proceed."""


class ArtifactWriteError(QuantFactorLabError, OSError):
    """Raised when a required reproducibility artifact cannot be persisted."""

    def __init__(self, artifact_path: object, reason: object) -> None:
        self.artifact_path = str(artifact_path)
        self.reason = str(reason)
        super().__init__(
            f"写入研究产物失败: path={self.artifact_path}, reason={self.reason}. 请检查输出目录权限和可用空间。"
        )


__all__ = [
    "AmbiguousFieldError",
    "ArtifactWriteError",
    "BacktestConfigurationError",
    "ConfigurationError",
    "DataQualityError",
    "DataReadError",
    "DataSchemaError",
    "FactorCalculationError",
    "InsufficientSampleError",
    "ModelTrainingError",
    "QuantFactorLabError",
    "SignalAlignmentError",
]
