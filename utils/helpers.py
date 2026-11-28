"""
PredictX - Utility Helper Functions
Common logging, formatting, mathematical helpers, and serialization utilities.
"""

import logging
import json
from pathlib import Path
from typing import Any, Dict, Union

# Configure unified project logger
def setup_logger(name: str = "PredictX", level: int = logging.INFO) -> logging.Logger:
    """Setup and return a configured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

logger = setup_logger()

def save_json(data: Dict[str, Any], filepath: Union[str, Path]) -> None:
    """Safely serialize dictionary data to JSON with indentation."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    logger.info(f"Saved JSON to {path}")

def load_json(filepath: Union[str, Path]) -> Dict[str, Any]:
    """Safely load JSON data from disk."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def kelvin_to_celsius(kelvin: float) -> float:
    """Convert temperature from Kelvin to Celsius."""
    return kelvin - 273.15

def celsius_to_kelvin(celsius: float) -> float:
    """Convert temperature from Celsius to Kelvin."""
    return celsius + 273.15

def format_percentage(val: float, decimals: int = 1) -> str:
    """Format float 0.0-1.0 as a clean percentage string."""
    return f"{val * 100:.{decimals}f}%"
