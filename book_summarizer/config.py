"""Settings shared by the whole app: paths, genres, languages, model and context limits, providers."""

import re
from pathlib import Path

import pymupdf
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent  # the project folder

PROMPTS_DIR = ROOT / "prompts"
PROMPT_FILES = ("system.md", "chunk.md", "chapter.md")
RESULTS_DIR = ROOT / "results"
BOOK_FORMATS = ("pdf", "epub", "mobi", "fb2")

# API keys can live in a .env file in the project folder (see .env.example).
load_dotenv(ROOT / ".env")

# E-books often carry CSS that MuPDF complains about on stderr; it is harmless.
pymupdf.TOOLS.mupdf_display_errors(False)

# Known genres get a friendly label and hint; any other folder in prompts/
# that holds the three prompt files shows up in the dropdown as well.
GENRES = {
    "nonfiction": ("Nonfiction", "Arguments, evidence, the author's position, and practical takeaways."),
    "fiction": ("Fiction", "Plot, characters, setting, themes, and open threads. Contains spoilers."),
    "math": ("Mathematics", "Definitions, theorems with full hypotheses, proof ideas, and examples in LaTeX."),
    "cs": ("Computer science", "Concepts, how algorithms and systems work, code, trade-offs, and pitfalls."),
}

# Summary languages: code -> (name in the dropdown, name used in the prompts,
# heading of the table of contents in the downloaded document, and
# "Key Takeaways" as a sample heading translation for LANGUAGE_RULE).
LANGUAGES = {
    "en": ("English", "English", "Contents", "Key Takeaways"),
    "kk": ("Қазақша", "Kazakh", "Мазмұны", "Негізгі түйіндер"),
    "ru": ("Русский", "Russian", "Содержание", "Ключевые выводы"),
}
DEFAULT_LANGUAGE = "en"

# Added to the end of both messages for every language but English, which the
# prompts are written in. Goes through ChatPromptTemplate like the prompt files.
LANGUAGE_RULE = (
    "\n\n---\n\n"
    "OUTPUT LANGUAGE: {language}. Write the whole response in natural, fluent {language}, "
    "whatever language the source is in. The section headings above are in English only as "
    "a template: never copy them in English. Write each one in {language}, keeping its number "
    'and Markdown level, the way "## 7. Key Takeaways" becomes "## 7. {heading_example}". '
    'Translate fixed phrases such as "Not specified" too. Keep code, identifiers, LaTeX, and '
    "names without an established {language} form exactly as in the source."
)

DEFAULT_MODEL = "qwen3.5:9b"
NUM_CTX = 40960
WHOLE_CHAPTER_TOKEN_LIMIT = 30_000
CHUNK_SIZE = 30_000
CHUNK_OVERLAP = 500
# Characters per token, measured with qwen3's tokenizer on Wikipedia text
# (English 4.3, Russian 2.5, Kazakh 1.4) and rounded down so estimates err high.
# "other" covers remaining scripts (accents, Greek, CJK, ...) conservatively.
CHARS_PER_TOKEN = {"ascii": 4.0, "cyrillic": 2.3, "kazakh": 1.3, "other": 1.0}
# Cyrillic text counts as Kazakh when its Kazakh-only letters pass this share
# (about 15% in Kazakh text, near 0% in Russian).
KAZAKH_SHARE = 0.02
FALLBACK_SECTION_PAGES = 20
MIN_CHAPTER_CHARS = 200

# Models with at least this many billion parameters read each chapter whole,
# in a context window grown to fit it (up to what the model supports).
LARGE_MODEL_PARAMS_B = 20
CTX_RESERVE = 8192  # room for the prompt, the answer, and any reasoning
CTX_SAFETY = 1.25  # len/4 undercounts tokens, most of all for non-English text
CTX_STEP = 4096
# On a Mac the model and its context share the computer's memory, and macOS
# lets the GPU use only part of it (about this share, unless the
# iogpu.wired_limit_mb setting says otherwise). What is left of that after
# the model is loaded holds the context, at about this many tokens per GB.
# Measured on a 24 GB Mac: a 13 GB model works with a 40k context, a 17 GB
# model fails on a 3k-token prompt.
MAC_GPU_MEMORY_SHARE = 0.75
CTX_TOKENS_PER_FREE_GB = 8192
MIN_NUM_CTX = 16384

# Where the model runs: id -> (name in the dropdown, short name, environment
# variables that may hold the API key, page where a key is created).
# "ollama" is local and needs no key. The "-cli" ones run the company's own
# command-line tool, signed in with a chat subscription (see CLI_TOOLS).
# The rest are paid APIs with a key.
LOCAL = "ollama"
PROVIDERS = {
    LOCAL: ("Ollama · on this computer, free", "Ollama", (), ""),
    "claude-cli": ("Claude · your subscription", "Anthropic", (), ""),
    "codex-cli": ("ChatGPT · your subscription", "OpenAI", (), ""),
    "gemini-cli": ("Gemini · your subscription", "Google", (), ""),
    "anthropic": (
        "Claude · Anthropic API",
        "Anthropic",
        ("ANTHROPIC_API_KEY",),
        "https://platform.claude.com/settings/keys",
    ),
    "openai": ("ChatGPT · OpenAI API", "OpenAI", ("OPENAI_API_KEY",), "https://platform.openai.com/api-keys"),
    "google": (
        "Gemini · Google API",
        "Google",
        ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
        "https://aistudio.google.com/apikey",
    ),
}
# Subscription access goes through the provider's official CLI, which holds
# the login itself; this app never sees a token. id -> (executable, name of
# the tool, command that signs in, command that reports the login or None,
# model choices offered besides the CLI's default, API-key variables removed
# from the tool's environment so it cannot quietly switch to paid API billing).
CLI_DEFAULT_MODEL = "default"
CLI_TOOLS = {
    "claude-cli": (
        "claude",
        "Claude Code",
        "claude auth login",
        ("auth", "status"),
        ("opus", "sonnet", "haiku"),
        ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
    ),
    "codex-cli": ("codex", "Codex CLI", "codex login", ("login", "status"), (), ("OPENAI_API_KEY", "CODEX_API_KEY")),
    "gemini-cli": ("gemini", "Gemini CLI", "gemini", None, (), ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
}
# Google's subscription is reached through the Antigravity CLI (`agy`) when it
# is installed, and through the older Gemini CLI otherwise.
ANTIGRAVITY = ("agy", "Antigravity CLI", "agy", None, (), ("GEMINI_API_KEY", "GOOGLE_API_KEY"))
# agy has no switch that removes its tools. In print mode it already refuses
# anything that needs a permission (commands, file writes); these rules also
# refuse the rest. Passed with --settings, so nothing is saved.
ANTIGRAVITY_SETTINGS = (
    '{"permissions":{"deny":["command(*)","write_file(*)","edit_file(*)","search_web","search_web(*)","read_url(*)"]}}'
)
ANTIGRAVITY_ERRORS = ("jetski:", "Error:", "AGY_ERROR")  # it reports these with exit code 0
CLI_TIMEOUT = 900  # seconds per request
CLI_GIVE_UP = ("login", "log in", "logged", "auth", "unauthorized", "usage limit", "rate limit", "quota")

# The model each hosted provider's dropdown starts on, when the account has it.
CLOUD_DEFAULT_MODELS = {"anthropic": "claude-opus-5-5"}

# Hosted models have long context windows, so chapters up to this size
# (estimated tokens) are sent whole. len/4 undercounts non-English text by
# up to half, and this still fits a 200k-token window then.
CLOUD_WHOLE_CHAPTER_TOKEN_LIMIT = 60_000
CLOUD_TIMEOUT = 600  # seconds per request
CLOUD_MAX_RETRIES = 2

# Claude: the most a single answer may take. Thinking counts towards it.
CLAUDE_MAX_TOKENS = 32_000
# Claude models that can decline a request on safety grounds and support
# handing it to another Claude model inside the same API call.
CLAUDE_FALLBACK_MODELS = (
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5",
    "claude-sonnet-5-5",
)
CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"

# OpenAI's model list mixes chat models with audio, image and embedding ones.
OPENAI_CHAT_MODEL = re.compile(r"(gpt-|chatgpt-|o\d)")
OPENAI_NOT_CHAT = re.compile(
    r"embed|tts|whisper|audio|realtime|image|dall-e|moderation|transcribe|search|instruct|codex|sora"
)

# Vocabulary cards: the less common English words of the chosen chapters.
# spaCy tags each word and lemminflect gives its dictionary form; wordfreq's
# Zipf score (log10 of uses per billion words: 7 for "the", 4 for
# "journey", 2 for "obstinate") tells everyday words from rare ones.
VOCAB_PROMPTS = "vocabulary"  # prompts/vocabulary/{system,cards}.md
NLP_MODEL = "en_core_web_sm"
NLP_PIECE_CHARS = 100_000  # spaCy works on pieces of this size, not a whole chapter
VOCAB_ZIPF_MIN = 0.5  # below this: typos, broken words, sound effects
VOCAB_ZIPF_MAX = 4.0  # default; above it, words most readers already know
VOCAB_MIN_WORD_LEN = 3
VOCAB_QUOTE_CHARS = (15, 200)  # length of a book sentence worth quoting on a card
VOCAB_DEFAULT_COUNT = 50
VOCAB_BATCH = 25  # words per model call; small local models lose track beyond this
CARD_FIELDS = ("word", "definition", "translation", "formed_from", "sentence")
