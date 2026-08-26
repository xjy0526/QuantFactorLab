"""Compatibility API collecting the project's public research functions."""

# The compatibility layer intentionally mirrors the former code.py namespace.
# ruff: noqa: F403

from quantfactorlab.backtest.grouping import *
from quantfactorlab.backtest.metrics import *
from quantfactorlab.backtest.plots import *
from quantfactorlab.config import *
from quantfactorlab.data.loader import *
from quantfactorlab.data.preprocess import *
from quantfactorlab.evaluation.labels import *
from quantfactorlab.evaluation.model_comparison import *
from quantfactorlab.evaluation.report import *
from quantfactorlab.evaluation.single_factor import *
from quantfactorlab.factors.core import *
from quantfactorlab.factors.preprocess import *
from quantfactorlab.models.base import *
from quantfactorlab.models.linear import *
from quantfactorlab.models.nonlinear import *

__all__ = [name for name in globals() if not name.startswith("_")]
