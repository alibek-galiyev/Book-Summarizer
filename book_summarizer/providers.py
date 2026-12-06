"""Hosted models (API keys) and subscription models (the provider's CLI).

Security: API keys are never cached or stored and are redacted from errors;
CLI tools run with API-key variables removed, tools and web access off, in a
throwaway directory."""

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import anthropic
import openai
import streamlit as st
from google import genai
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from .config import (
    ANTIGRAVITY,
    ANTIGRAVITY_ERRORS,
    ANTIGRAVITY_SETTINGS,
    CLAUDE_FALLBACK_BETA,
    CLAUDE_FALLBACK_MODELS,
    CLAUDE_MAX_TOKENS,
    CLI_DEFAULT_MODEL,
    CLI_GIVE_UP,
    CLI_TIMEOUT,
    CLI_TOOLS,
    CLOUD_MAX_RETRIES,
    CLOUD_TIMEOUT,
    LOCAL,
    NUM_CTX,
    OPENAI_CHAT_MODEL,
    OPENAI_NOT_CHAT,
    PROVIDERS,
)
from .local_models import get_llm

logger = logging.getLogger(__name__)

# ---------- hosted (paid API) models ----------


def env_api_key(provider):
    """The provider's API key from the environment or .env, or ""."""
    for name in PROVIDERS[provider][2]:
        if os.environ.get(name, "").strip():
            return os.environ[name].strip()
    return ""


def redact(text, secret):
    """Error messages are shown and stored; make sure a key never rides along."""
    return text.replace(secret, "•••") if secret else text


def list_cloud_models(provider, api_key):
    """Chat model ids the key has access to, asked from the provider itself,
    so the list never goes stale. Raises if the key is rejected."""
    if provider == "anthropic":
        client = anthropic.Anthropic(api_key=api_key, timeout=30)
        return [m.id for m in client.models.list()]  # newest first
    if provider == "openai":
        ids = sorted((m.id for m in openai.OpenAI(api_key=api_key, timeout=30).models.list()), reverse=True)
        if os.environ.get("OPENAI_BASE_URL"):  # another OpenAI-compatible service: its own names
            return ids
        return [i for i in ids if OPENAI_CHAT_MODEL.match(i) and not OPENAI_NOT_CHAT.search(i)]
    client = genai.Client(api_key=api_key)  # kept in a variable: it closes when collected
    ids = [
        m.name.removeprefix("models/")
        for m in client.models.list()
        if m.name and "generateContent" in (m.supported_actions or [])
    ]
    return sorted((i for i in ids if i.startswith("gemini")), reverse=True)


def claude_llm(model, api_key):
    """Claude through Anthropic's own SDK, as a step of the chain: takes the
    filled-in prompt, returns the answer text."""
    client = anthropic.Anthropic(api_key=api_key, timeout=CLOUD_TIMEOUT, max_retries=CLOUD_MAX_RETRIES)
    try:  # older models have a lower output cap than CLAUDE_MAX_TOKENS
        max_tokens = min(CLAUDE_MAX_TOKENS, client.models.retrieve(model).max_tokens or CLAUDE_MAX_TOKENS)
    except Exception as exc:  # the key may be in the message, so no traceback
        logger.warning("Couldn't read the output cap of %s (%s); using 16,000", model, redact(str(exc), api_key))
        max_tokens = 16_000

    def call(prompt_value):
        messages = prompt_value.to_messages()
        request = {
            "model": model,
            "max_tokens": max_tokens,
            "system": "\n\n".join(m.text for m in messages if m.type == "system"),
            "messages": [{"role": "user", "content": m.text} for m in messages if m.type != "system"],
        }
        # Streamed, so a long answer cannot run into an HTTP timeout.
        if model.startswith(CLAUDE_FALLBACK_MODELS):
            stream = client.beta.messages.stream(**request, betas=[CLAUDE_FALLBACK_BETA], fallbacks="default")
        else:
            stream = client.messages.stream(**request)
        with stream as events:
            message = events.get_final_message()
        if message.stop_reason == "refusal":
            raise RuntimeError("Claude declined to summarize this text (safety refusal). Try another model.")
        text = "".join(block.text for block in message.content if block.type == "text")
        if message.stop_reason == "max_tokens":
            text += "\n\n*[The answer was cut off at the model's output limit.]*"
        return text

    return RunnableLambda(call)


# ---------- subscription models, through the provider's CLI ----------


def cli_tool(provider):
    """The CLI_TOOLS entry of a subscription provider."""
    if provider == "gemini-cli" and shutil.which(ANTIGRAVITY[0]):
        return ANTIGRAVITY
    return CLI_TOOLS[provider]


@st.cache_data(ttl=600, show_spinner=False)
def antigravity_models():
    """Model ids `agy models` lists for the signed-in plan, or [] if it fails."""
    try:
        done = subprocess.run([ANTIGRAVITY[0], "models"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        logger.warning("`agy models` failed", exc_info=True)
        return []
    return [line.split("\t")[0].strip() for line in done.stdout.splitlines() if "\t" in line]


def cli_command(provider, executable, model, system, workdir):
    """The command line that makes a coding-agent CLI answer one prompt as a
    plain model: no tools, no user configuration, nothing kept afterwards.
    Returns (command, file the answer is written to, or None for stdout)."""
    chosen = [] if model == CLI_DEFAULT_MODEL else ["--model", model]
    if provider == "claude-cli":
        return [
            executable,
            "--print",
            "--output-format",
            "text",
            "--system-prompt",
            system,
            "--tools",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--setting-sources",
            "",
            "--no-session-persistence",
            *chosen,
        ], None
    if provider == "codex-cli":
        output = Path(workdir) / "response.md"
        return [
            executable,
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "-C",
            workdir,
            "-c",
            'forced_login_method="chatgpt"',
            "-c",
            "features.shell_tool=false",
            "-c",
            'web_search="disabled"',
            "-o",
            str(output),
            *chosen,
            "-",
        ], output
    if Path(executable).name == ANTIGRAVITY[0]:
        # No prompt flag: with one, agy ignores stdin. Piped stdin alone
        # already means "answer once and exit".
        return [
            executable,
            "--sandbox",
            "--disable-slash-commands",
            "--settings",
            ANTIGRAVITY_SETTINGS,
            "--output-format",
            "text",
            "--print-timeout",
            f"{CLI_TIMEOUT - 30}s",
            *chosen,
        ], None
    return [
        executable,
        "--prompt",
        "Write the response now.",
        "--approval-mode",
        "plan",
        "--skip-trust",
        "--extensions",
        "none",
        "--allowed-mcp-server-names",
        "none",
        "--output-format",
        "text",
        *chosen,
    ], None


def cli_llm(provider, model):
    """A subscription model as a step of the chain: takes the filled-in prompt,
    runs the provider's CLI once, returns the answer text."""
    program, tool, login, _, _, key_names = cli_tool(provider)
    executable = shutil.which(program)
    if not executable:
        raise RuntimeError(f"{tool} is not installed (no `{program}` command).")
    env = {k: v for k, v in os.environ.items() if k not in key_names}

    def call(prompt_value):
        messages = prompt_value.to_messages()
        system = "\n\n".join(m.text for m in messages if m.type == "system")
        human = "\n\n".join(m.text for m in messages if m.type != "system")
        # The book text travels on stdin as data, never as part of a command.
        # An empty folder as the working directory: no project files or
        # instructions for the tool to pick up.
        with tempfile.TemporaryDirectory(prefix="book-cli-") as workdir:
            command, output = cli_command(provider, executable, model, system, workdir)
            # Only Claude's CLI takes a system prompt of its own.
            stdin = human if provider == "claude-cli" else f"{system}\n\n---\n\n{human}"
            error = ""
            for _attempt in range(2):
                try:
                    done = subprocess.run(
                        command,
                        input=stdin,
                        text=True,
                        capture_output=True,
                        timeout=CLI_TIMEOUT,
                        env=env,
                        cwd=workdir,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    error = f"{tool} gave no answer in {CLI_TIMEOUT} s."
                    continue
                answer = output.read_text(encoding="utf-8") if output and output.exists() else done.stdout
                failed = (
                    done.returncode != 0
                    or not answer.strip()
                    or (output and not output.exists())
                    or (program == ANTIGRAVITY[0] and answer.lstrip().startswith(ANTIGRAVITY_ERRORS))
                )
                if not failed:
                    return answer
                said = f"{done.stdout}\n{done.stderr}"
                # without the stack-trace lines some of these tools print
                details = "\n".join(
                    line for line in said.splitlines() if line.strip() and not line.startswith("    at ")
                )[-600:]
                error = f"{tool} failed: {details}"
                if any(word in said.lower() for word in CLI_GIVE_UP):
                    raise RuntimeError(
                        f"{error}\n\nSign in with `{login}` in a terminal, or check your plan's usage limits."
                    )
            raise RuntimeError(error)

    return RunnableLambda(call)


@st.cache_data(ttl=60, show_spinner=False)
def cli_logged_in(provider):
    """True / False when the CLI can say whether it is signed in, None when it
    has no such command (Gemini) or the check itself failed."""
    program, _, _, status, _, _ = cli_tool(provider)
    executable = shutil.which(program)
    if not executable or not status:
        return None
    try:
        done = subprocess.run([executable, *status], capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired):
        logger.debug("Couldn't check the %s login", provider, exc_info=True)
        return None
    text = (done.stdout + done.stderr).lower()
    if "not logged in" in text or '"loggedin": false' in text:
        return False
    return done.returncode == 0


def cloud_llm(provider, model, api_key):
    """A hosted model. Deliberately not cached: an st.cache_resource entry
    would keep the key in memory shared by every visitor of the app.
    No temperature either; several current models reject the setting."""
    if provider == "anthropic":
        return claude_llm(model, api_key)
    if provider == "openai":
        return ChatOpenAI(model=model, api_key=api_key, timeout=CLOUD_TIMEOUT, max_retries=CLOUD_MAX_RETRIES)
    return ChatGoogleGenerativeAI(
        model=model, google_api_key=api_key, timeout=CLOUD_TIMEOUT, max_retries=CLOUD_MAX_RETRIES
    )


def make_llm(provider, model, api_key="", think=False, num_ctx=NUM_CTX):
    if provider == LOCAL:
        return get_llm(model, think, num_ctx or NUM_CTX)
    if provider in CLI_TOOLS:
        return cli_llm(provider, model)
    return cloud_llm(provider, model, api_key)
