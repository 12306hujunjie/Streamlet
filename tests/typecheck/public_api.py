"""Static typing contract checks for the Streamlet v3 public API."""

from __future__ import annotations

from typing_extensions import assert_type

import streamlet

assert_type(streamlet.__version__, str)
