import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from rapidfuzz import fuzz

from sentineldesk import config

MatchType = Literal["exact", "alias", "fuzzy", "ambiguous", "none"]

_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_FILLER_WORDS = frozenset(
    {"the", "my", "app", "application", "program", "browser", "folder", "directory"}
)
_AMBIGUOUS_FLOOR_SCORE = 65.0

DEFAULT_APP_ALIASES: dict[str, str] = {
    "chrom": "chrome",
    "krome": "chrome",
    "chroem": "chrome",
    "google chrome": "chrome",
    "google": "chrome",
    "microsoft edge": "edge",
    "ms edge": "edge",
    "edg": "edge",
    "notpad": "notepad",
    "note pad": "notepad",
    "vs code": "vscode",
    "vsc": "vscode",
    "visual studio code": "vscode",
    "vs": "vscode",
    "whats app": "whatsapp",
    "watsapp": "whatsapp",
    "what app": "whatsapp",
    "whatsap": "whatsapp",
    "spotfy": "spotify",
    "spotifi": "spotify",
    "calc": "calculator",
    "calculater": "calculator",
    "file explorer": "explorer",
    "my computer": "explorer",
    "windows explorer": "explorer",
    "taskmgr": "task manager",
    "ms paint": "paint",
}

DEFAULT_FOLDER_ALIASES: dict[str, str] = {
    "desk top": "desktop",
    "desktp": "desktop",
    "dsktop": "desktop",
    "downlods": "downloads",
    "downlod": "downloads",
    "download": "downloads",
    "docs": "documents",
    "doc": "documents",
    "document": "documents",
    "documnts": "documents",
    "my documents": "documents",
}


@dataclass(frozen=True)
class FuzzyMatchResult:
    resolved: str | None
    score: float
    match_type: MatchType
    candidates: list[str] = field(default_factory=list)


def normalize_spoken_target(text: str) -> str:
    """Lowercases, removes punctuation, collapses spaces, and strips leading/trailing filler words."""
    lowered = str(text or "").lower()
    stripped = _NON_ALNUM_SPACE_RE.sub(" ", lowered)
    base = _MULTI_SPACE_RE.sub(" ", stripped).strip()
    if not base:
        return ""

    tokens = base.split()
    while tokens and tokens[0] in _FILLER_WORDS:
        tokens.pop(0)
    while tokens and tokens[-1] in _FILLER_WORDS:
        tokens.pop()
    return " ".join(tokens) if tokens else base


def resolve_from_registry(
    query: str,
    registry_keys: Iterable[str],
    aliases: Mapping[str, str] | None = None,
    *,
    canonical_targets: Mapping[str, str] | None = None,
    min_score: float | None = None,
    min_margin: float | None = None,
    min_query_len: int | None = None,
) -> FuzzyMatchResult:
    """Deterministically resolves a spoken query against allowlisted keys with strict guards."""
    score_gate = float(
        min_score if min_score is not None else getattr(config, "FUZZY_MATCH_MIN_SCORE", 80.0)
    )
    margin_gate = float(
        min_margin if min_margin is not None else getattr(config, "FUZZY_MATCH_MIN_MARGIN", 10.0)
    )
    len_gate = int(
        min_query_len
        if min_query_len is not None
        else getattr(config, "FUZZY_MATCH_MIN_QUERY_LEN", 3)
    )

    norm_query = normalize_spoken_target(query)
    if not norm_query:
        return FuzzyMatchResult(resolved=None, score=0.0, match_type="none")

    keys = list(registry_keys)
    norm_to_key: dict[str, str] = {}
    for key in keys:
        norm_key = normalize_spoken_target(key)
        if norm_key and norm_key not in norm_to_key:
            norm_to_key[norm_key] = key

    # 1. Exact match against normalized registry keys
    if norm_query in norm_to_key:
        hit = norm_to_key[norm_query]
        return FuzzyMatchResult(resolved=hit, score=100.0, match_type="exact", candidates=[hit])

    # Build validated alias map pointing strictly to keys that exist in the registry
    valid_aliases: dict[str, str] = {}
    if aliases:
        for alias_raw, target_raw in aliases.items():
            norm_alias = normalize_spoken_target(alias_raw)
            norm_target = normalize_spoken_target(target_raw)
            if norm_alias and norm_target in norm_to_key:
                valid_aliases[norm_alias] = norm_to_key[norm_target]

    # 2. Exact match against validated aliases
    if norm_query in valid_aliases:
        hit = valid_aliases[norm_query]
        return FuzzyMatchResult(resolved=hit, score=100.0, match_type="alias", candidates=[hit])

    # 3. Guard against short noise before fuzzy matching
    if len(norm_query) < len_gate:
        return FuzzyMatchResult(resolved=None, score=0.0, match_type="none")

    # 4. Score using ratio + token_sort_ratio ONLY (never partial_ratio)
    best_by_key: dict[str, float] = {}
    best_by_group: dict[str, tuple[str, float]] = {}

    def _record_candidate(candidate_text: str, canonical_key: str) -> None:
        score = max(
            float(fuzz.ratio(norm_query, candidate_text)),
            float(fuzz.token_sort_ratio(norm_query, candidate_text)),
        )
        if score > best_by_key.get(canonical_key, -1.0):
            best_by_key[canonical_key] = score
        group_id = (
            canonical_targets.get(canonical_key, canonical_key)
            if canonical_targets is not None
            else canonical_key
        )
        prev = best_by_group.get(group_id)
        if prev is None or score > prev[1]:
            best_by_group[group_id] = (canonical_key, score)

    for norm_key, orig_key in norm_to_key.items():
        _record_candidate(norm_key, orig_key)
    for norm_alias, orig_key in valid_aliases.items():
        _record_candidate(norm_alias, orig_key)

    if not best_by_group:
        return FuzzyMatchResult(resolved=None, score=0.0, match_type="none")

    ranked = sorted(best_by_group.values(), key=lambda pair: (-pair[1], pair[0]))
    top_key, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else -1.0

    # 5. Accept only if score strictly exceeds min_score AND margin >= min_margin (or single group)
    if top_score > score_gate and (len(ranked) == 1 or (top_score - second_score) >= margin_gate):
        return FuzzyMatchResult(
            resolved=top_key,
            score=round(top_score, 2),
            match_type="fuzzy",
            candidates=[top_key],
        )

    # 6. Ambiguous if plausible candidate(s) exist above floor, else none
    if top_score >= _AMBIGUOUS_FLOOR_SCORE:
        top_candidates = [k for k, s in ranked[:3] if s >= _AMBIGUOUS_FLOOR_SCORE]
        return FuzzyMatchResult(
            resolved=None,
            score=round(top_score, 2),
            match_type="ambiguous",
            candidates=top_candidates,
        )

    return FuzzyMatchResult(resolved=None, score=round(top_score, 2), match_type="none")


def resolve_app_name(
    spoken_name: str,
    registry: Mapping[str, str],
    aliases: Mapping[str, str] | None = None,
) -> FuzzyMatchResult:
    """Resolves a spoken app name against an allowlisted app registry (grouping identical targets)."""
    return resolve_from_registry(
        spoken_name,
        registry.keys(),
        aliases=DEFAULT_APP_ALIASES if aliases is None else aliases,
        canonical_targets=registry,
    )


def resolve_folder_name(
    spoken_name: str,
    approved_folders: Iterable[Path],
    aliases: Mapping[str, str] | None = None,
) -> FuzzyMatchResult:
    """Resolves a spoken logical folder name strictly against approved folder names."""
    folder_keys = {p.name.lower(): p.name.lower() for p in approved_folders}
    return resolve_from_registry(
        spoken_name,
        folder_keys.keys(),
        aliases=DEFAULT_FOLDER_ALIASES if aliases is None else aliases,
    )
