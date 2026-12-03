"""JLWR core model components; no datasets or fitted weights are bundled."""

__version__ = "0.3.0"


def __getattr__(name):
    if name == "JLWR":
        from .model import JLWR
        return JLWR
    raise AttributeError(name)
