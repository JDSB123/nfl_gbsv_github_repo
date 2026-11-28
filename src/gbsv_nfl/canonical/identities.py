"""Canonicalization helpers for non-team human/entity identities."""

import re
from uuid import NAMESPACE_URL, uuid5

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def canonical_text_token(value: str) -> str:
    """Lowercase, trim, and collapse punctuation/whitespace for stable matching."""
    normalized_text = _NON_ALNUM.sub(" ", value.lower()).strip()
    return " ".join(part for part in normalized_text.split(" ") if part)


def canonical_optional_text_token(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    normalized_text = canonical_text_token(text)
    return normalized_text or None


def canonical_named_identity(namespace: str, value: str) -> str:
    """Deterministic UUID identity for a normalized text value under a namespace."""
    normalized = canonical_text_token(value)
    seed = f"nfl|{namespace}|{normalized}"
    return str(uuid5(NAMESPACE_URL, seed))


def canonical_provider_identity(provider: str, entity: str, provider_id: str) -> str:
    """Stable internal UUID for an explicit provider entity ID; never fuzzy-matched."""
    source = provider.strip().lower()
    kind = entity.strip().lower()
    identifier = provider_id.strip()
    if not source or not kind or not identifier:
        raise ValueError("provider, entity, and provider_id are required")
    return str(uuid5(NAMESPACE_URL, f"nfl|{source}|{kind}|{identifier}"))
