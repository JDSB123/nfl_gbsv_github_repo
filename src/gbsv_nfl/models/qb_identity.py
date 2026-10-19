"""QB identity joins: GSIS IDs first, unambiguous name aliases second.

An initial and surname are an alias, never a canonical identity. Two players that
share that alias remain separate; an observation that cannot distinguish them is
unresolved. The index is built from observations available to the prediction.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable

QB_IDENTITY_VERSION = "gsis_or_unique_name_v2"
_SUFFIX = re.compile(r"\s+(jr|sr|ii|iii|iv|v)\.?$", re.IGNORECASE)


def player_id_key(player_id: str | None) -> str | None:
    value = (player_id or "").strip()
    return None if value.lower() in {"", "na", "nan", "none", "null"} else f"gsis:{value}"


def _parts(name: str | None) -> tuple[str, ...]:
    value = _SUFFIX.sub("", (name or "").strip()).lower()
    if value in {"", "na", "nan", "none", "null"}:
        return ()
    return tuple(re.findall(r"[a-z]+", value.replace("'", "").replace("-", "")))


def full_name_key(name: str | None) -> str:
    """Normalize a full name without discarding its given-name information."""
    return "".join(_parts(name))


def _alias(name: str | None) -> str:
    parts = _parts(name)
    return f"{parts[0][0]}:{parts[-1]}" if len(parts) > 1 else ""


def _is_initial_name(name: str | None) -> bool:
    parts = _parts(name)
    return len(parts) > 1 and all(len(part) == 1 for part in parts[:-1])


class QbIdentityIndex:
    """Resolve names against an explicit set of (name, GSIS ID) observations.

    Full names sharing an initial are never merged. ID-less abbreviated records
    join only when all known candidates for the alias agree. A surname alone is
    unresolved unless the observation supplies a canonical ID.
    """

    def __init__(self, observations: Iterable[tuple[str | None, str | None]]) -> None:
        rows = list(observations)
        self._exact: dict[str, set[str]] = defaultdict(set)
        self._aliases: dict[str, set[str]] = defaultdict(set)
        self._full_names: dict[str, set[str]] = defaultdict(set)
        self._display_names: dict[str, dict[str, str]] = defaultdict(dict)

        # IDs are canonical even when the provider has only an abbreviated name.
        for name, player_id in rows:
            key = player_id_key(player_id)
            if key is not None:
                self._register(name, key)

        full_by_alias: dict[str, set[str]] = defaultdict(set)
        for name, player_id in rows:
            if (
                player_id_key(player_id) is None
                and len(_parts(name)) > 1
                and not _is_initial_name(name)
            ):
                full_by_alias[_alias(name)].add(full_name_key(name))

        for name, player_id in rows:
            nk = full_name_key(name)
            if (
                len(_parts(name)) < 2
                or player_id_key(player_id) is not None
                or _is_initial_name(name)
            ):
                continue
            exact = self._exact.get(nk, set())
            if len(exact) > 1:
                continue
            if exact:
                key = next(iter(exact))
            else:
                alias = _alias(name)
                candidates = self._aliases.get(alias, set())
                candidate = next(iter(candidates)) if len(candidates) == 1 else None
                # A unique full name can bridge a provider's initial-only ID row.
                # Multiple full names for the same initial make that bridge unsafe.
                if (
                    candidate is not None
                    and not self._full_names[candidate]
                    and len(full_by_alias[alias]) == 1
                ):
                    key = candidate
                else:
                    key = f"name:{nk}"
            self._register(name, key)

        for name, player_id in rows:
            if player_id_key(player_id) is not None or not _is_initial_name(name):
                continue
            candidates = self._aliases.get(_alias(name), set())
            if len(candidates) > 1:
                continue
            key = next(iter(candidates)) if candidates else f"initial:{full_name_key(name)}"
            self._register(name, key)

    def _register(self, name: str | None, key: str) -> None:
        nk = full_name_key(name)
        if len(_parts(name)) < 2:
            return
        self._exact[nk].add(key)
        alias = _alias(name)
        if alias:
            self._aliases[alias].add(key)
        if not _is_initial_name(name):
            self._full_names[key].add(nk)
            self._display_names[key].setdefault(nk, (name or "").strip())

    def full_name_for_id(self, player_id: str | None) -> str | None:
        """The uniquely documented full name for an explicit GSIS ID, if available."""
        key = player_id_key(player_id)
        names = self._display_names.get(key, {}) if key is not None else {}
        return next(iter(names.values())) if len(names) == 1 else None

    def resolve(self, name: str | None, player_id: str | None = None) -> str | None:
        key = player_id_key(player_id)
        if key is not None:
            return key
        nk = full_name_key(name)
        if len(_parts(name)) < 2:
            return None
        candidates = self._aliases.get(_alias(name), set())
        # Even an exact initial-only spelling is ambiguous when another known
        # player shares those initials; do not let arrival order choose a player.
        if _is_initial_name(name):
            return next(iter(candidates)) if len(candidates) == 1 else None
        exact = self._exact.get(nk, set())
        if exact:
            return next(iter(exact)) if len(exact) == 1 else None
        if len(candidates) == 1:
            key = next(iter(candidates))
            if not self._full_names[key]:
                return key  # the only source spelling is abbreviated
        return None

    def describe(self, name: str | None, player_id: str | None = None) -> dict[str, str | None]:
        key = self.resolve(name, player_id)
        if key is None:
            method = "unresolved"
        elif player_id_key(player_id) is not None:
            method = "gsis_id"
        elif full_name_key(name) in self._exact and not _is_initial_name(name):
            method = "full_name"
        else:
            method = "unique_initial_alias"
        return {"identity_key": key, "method": method}
