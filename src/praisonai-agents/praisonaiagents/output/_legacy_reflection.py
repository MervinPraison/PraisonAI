"""Reflection output for the long-standing export from praisonaiagents.main."""

from typing import Literal

from pydantic import BaseModel


class ReflectionOutput(BaseModel):
    __module__ = "praisonaiagents.main"
    reflection: str
    satisfactory: Literal["yes", "no"]
