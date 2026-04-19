"""Explicit lookup table: tool_call_format string → parser instance."""
from __future__ import annotations

from techne.parser.base import Parser
from techne.parser.gemma4 import Gemma4Parser
from techne.parser.generic import GenericParser
from techne.parser.hermes import HermesParser
from techne.parser.mistral import MistralParser
from techne.parser.qwen import QwenParser

_PARSERS: dict[str, Parser] = {
    "gemma4_tokens": Gemma4Parser(),
    "hermes_xml": HermesParser(),
    "qwen_json": QwenParser(),
    "mistral_json": MistralParser(),
    "openai_json": GenericParser(),
    "anthropic_xml": GenericParser(),
    "none": GenericParser(),
    "unknown": GenericParser(),
}

_GENERIC = GenericParser()


def get_parser(tool_call_format: str) -> Parser:
    return _PARSERS.get(tool_call_format, _GENERIC)
