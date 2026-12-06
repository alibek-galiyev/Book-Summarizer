"""Local Ollama models: discovery, size, and how much context fits in memory."""

import logging
import math
import os
import re
import subprocess
import sys

import ollama
import streamlit as st
from langchain_ollama import ChatOllama

from .config import (
    CLOUD_WHOLE_CHAPTER_TOKEN_LIMIT,
    CTX_RESERVE,
    CTX_SAFETY,
    CTX_STEP,
    CTX_TOKENS_PER_FREE_GB,
    DEFAULT_MODEL,
    LARGE_MODEL_PARAMS_B,
    LOCAL,
    MAC_GPU_MEMORY_SHARE,
    MIN_NUM_CTX,
    NUM_CTX,
    WHOLE_CHAPTER_TOKEN_LIMIT,
)
from .extraction import estimate_tokens

logger = logging.getLogger(__name__)


@st.cache_data(ttl=30, show_spinner=False)
def list_models():
    """Names of locally available Ollama chat models, or None if Ollama is unreachable."""
    try:
        names = [m.model for m in ollama.list().models]
    except Exception:
        logger.debug("Ollama is unreachable", exc_info=True)
        return None
    return sorted(n for n in names if n and "embed" not in n)


@st.cache_data(show_spinner=False)
def supports_thinking(model):
    try:
        return "thinking" in (ollama.show(model).capabilities or [])
    except Exception:
        logger.warning("Couldn't read the capabilities of %s; thinking is off", model, exc_info=True)
        return False


@st.cache_data(show_spinner=False)
def model_info(model):
    """(parameters in billions, longest context the model supports).

    Falls back to (0.0, NUM_CTX) when Ollama doesn't report them.
    """
    try:
        shown = ollama.show(model)
    except Exception:
        logger.warning("Couldn't read the size of %s; assuming a small model", model, exc_info=True)
        return 0.0, NUM_CTX
    size = re.fullmatch(r"([\d.]+)\s*([KMBT])", (shown.details.parameter_size or "").strip().upper())
    scale = {"K": 1e-6, "M": 1e-3, "B": 1.0, "T": 1e3}
    params = float(size.group(1)) * scale[size.group(2)] if size else 0.0
    max_ctx = next(
        (int(v) for k, v in (shown.modelinfo or {}).items() if k.endswith(".context_length")),
        NUM_CTX,
    )
    return params, max_ctx


@st.cache_data(ttl=30, show_spinner=False)
def memory_gb(model):
    """(memory the GPU may use, size of the model) in GB, or None when that
    says nothing about what fits: unknown, or not a Mac, where the model
    sits in the graphics card's own memory."""
    if sys.platform != "darwin":
        return None
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
        size = next(m.size for m in ollama.list().models if m.model == model) / 2**30
    except Exception:
        logger.warning("Couldn't measure memory for %s; not capping the context", model, exc_info=True)
        return None
    usable = total * MAC_GPU_MEMORY_SHARE
    try:  # a limit the user has set by hand, in MB; 0 means the default
        done = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True, timeout=5)
        usable = int(done.stdout.strip()) / 1024 or usable
    except (OSError, ValueError, subprocess.TimeoutExpired):
        logger.debug("No iogpu.wired_limit_mb; using the default GPU share", exc_info=True)
    return usable, size


def context_that_fits(model):
    """Context tokens the memory beside the model can hold, None if unknown."""
    memory = memory_gb(model)
    if not memory:
        return None
    usable, size = memory
    return max(int((usable - size) * CTX_TOKENS_PER_FREE_GB), 0) // CTX_STEP * CTX_STEP


def context_cap(model):
    """Longest context to ask of a local model: what it supports, or less when
    the memory left beside the model would not hold that much."""
    max_ctx = model_info(model)[1]
    fits = context_that_fits(model)
    return max_ctx if fits is None else min(max_ctx, max(fits, MIN_NUM_CTX))


def whole_chapter_limit(model, provider=LOCAL):
    """Largest chapter (in estimated tokens) the model gets in one piece."""
    if provider != LOCAL:
        return CLOUD_WHOLE_CHAPTER_TOKEN_LIMIT
    cap = context_cap(model)
    if cap < NUM_CTX:  # tight on memory: smaller pieces than usual
        return int((cap - CTX_RESERVE) / CTX_SAFETY)
    if model_info(model)[0] < LARGE_MODEL_PARAMS_B:
        return WHOLE_CHAPTER_TOKEN_LIMIT
    return max(WHOLE_CHAPTER_TOKEN_LIMIT, int((cap - CTX_RESERVE) / CTX_SAFETY))


def context_size(chapters, model, provider=LOCAL):
    """Context window for a run: the default, or for a large model just enough
    for the biggest chapter that is sent whole. One size for the whole run,
    because Ollama reloads the model whenever it changes. None for hosted
    models, whose window is fixed by the provider."""
    if provider != LOCAL:
        return None
    cap = context_cap(model)
    limit = whole_chapter_limit(model)
    if limit <= WHOLE_CHAPTER_TOKEN_LIMIT:
        return min(NUM_CTX, cap)
    sizes = [estimate_tokens(c.text) for c in chapters]
    biggest = max((s for s in sizes if s < limit), default=0)
    needed = math.ceil((biggest * CTX_SAFETY + CTX_RESERVE) / CTX_STEP) * CTX_STEP
    return min(max(needed, NUM_CTX), cap)


@st.cache_resource
def get_llm(model=DEFAULT_MODEL, think=False, num_ctx=NUM_CTX):
    # reasoning=None leaves the model's default behavior; False switches the
    # hidden reasoning pass off, which only models with that capability accept.
    reasoning = False if not think and supports_thinking(model) else None
    return ChatOllama(model=model, num_ctx=num_ctx, temperature=0.2, reasoning=reasoning)
