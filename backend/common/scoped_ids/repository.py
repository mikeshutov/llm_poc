from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from common.data.serialization import sanitize_for_json_storage
from db.connection import get_connection


ITEM_TYPE_EVIDENCE = "evidence"


@dataclass(frozen=True)
class ScopedIdType:
    name: str
    pattern: str

    def render(self, parameters: Sequence[Any]) -> str:
        try:
            return self.pattern.format(*parameters)
        except (IndexError, KeyError, ValueError) as exc:
            raise ValueError(
                f"Invalid parameters for scoped ID type '{self.name}'"
            ) from exc


@dataclass(frozen=True)
class ResolvedScopedId:
    type: ScopedIdType
    value: str
    components: tuple[str, ...]


SCOPED_ID_TYPES: dict[str, ScopedIdType] = {
    ITEM_TYPE_EVIDENCE: ScopedIdType(
        name=ITEM_TYPE_EVIDENCE,
        pattern="c{}_r{}_e{}",
    ),
}


def register_scoped_id_type(scoped_type: ScopedIdType) -> None:
    if not isinstance(scoped_type, ScopedIdType) or not scoped_type.name.strip():
        raise ValueError("A scoped ID type with a non-empty name is required")
    if not scoped_type.pattern.strip():
        raise ValueError("A scoped ID type with a non-empty pattern is required")
    SCOPED_ID_TYPES[scoped_type.name] = scoped_type


class ScopedIdRepository:
    """Creates and resolves user-scoped IDs for registered item types."""

    def __init__(self, conn: psycopg.Connection | None = None):
        self._conn = conn or get_connection()

    def ensure_scoped_ids(
        self,
        item_type: str,
        canonical_ids: Sequence[str],
        *,
        pattern: str | None = None,
        parameters: Sequence[Sequence[Any]],
        user_id: str,
    ) -> dict[str, str]:
        scoped_type = _get_scoped_id_type(item_type, pattern)
        user_id = _require_user_id(user_id)
        normalized = _normalize_values(canonical_ids)
        if not normalized:
            return {}
        if len(parameters) != len(normalized):
            raise ValueError("One parameter array is required for each canonical ID")

        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT canonical_id, scoped_id, components
                FROM scoped_id
                WHERE user_id = %s
                  AND item_type = %s
                  AND canonical_id = ANY(%s)
                """,
                (user_id, scoped_type.name, normalized),
            )
            scoped_ids = {row["canonical_id"]: row["scoped_id"] for row in cur.fetchall()}

            missing = [value for value in normalized if value not in scoped_ids]
            if not missing:
                return scoped_ids

            parameters_by_id = dict(zip(normalized, parameters, strict=True))
            for canonical_id in missing:
                item_parameters = tuple(parameters_by_id[canonical_id])
                scoped_id = scoped_type.render(item_parameters)
                cur.execute(
                    """
                    INSERT INTO scoped_id (
                        item_type, scoped_id, canonical_id, user_id, components
                    ) VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (user_id, item_type, canonical_id) DO UPDATE
                    SET scoped_id = scoped_id.scoped_id
                    RETURNING canonical_id, scoped_id
                    """,
                    (
                        scoped_type.name,
                        scoped_id,
                        canonical_id,
                        user_id,
                        Jsonb(sanitize_for_json_storage(item_parameters)),
                    ),
                )
                row = cur.fetchone()
                scoped_ids[row["canonical_id"]] = row["scoped_id"]
        return scoped_ids

    def resolve_to_canonical(
        self,
        item_type: str,
        values: Sequence[str],
        *,
        user_id: str,
    ) -> dict[str, str]:
        item_type = _get_scoped_id_type(item_type).name
        user_id = _require_user_id(user_id)
        normalized = _normalize_values(values)
        if not normalized:
            return {}
        rows = self._find_rows(item_type, normalized, user_id)
        resolved: dict[str, str] = {}
        for row in rows:
            resolved[row["canonical_id"]] = row["canonical_id"]
            resolved[row["scoped_id"]] = row["canonical_id"]
        return {value: resolved[value] for value in normalized if value in resolved}

    def resolve_to_scoped_id(
        self,
        item_type: str,
        values: Sequence[str],
        *,
        user_id: str,
    ) -> dict[str, str]:
        item_type = _get_scoped_id_type(item_type).name
        user_id = _require_user_id(user_id)
        normalized = _normalize_values(values)
        if not normalized:
            return {}
        rows = self._find_rows(item_type, normalized, user_id)
        resolved: dict[str, str] = {}
        for row in rows:
            resolved[row["canonical_id"]] = row["scoped_id"]
            resolved[row["scoped_id"]] = row["scoped_id"]
        return {value: resolved[value] for value in normalized if value in resolved}

    def resolve(
        self,
        item_type: str,
        value: str,
        *,
        user_id: str,
    ) -> ResolvedScopedId | None:
        scoped_type = _get_scoped_id_type(item_type)
        rows = self._find_rows(scoped_type.name, [value], _require_user_id(user_id))
        if not rows:
            return None
        row = rows[0]
        raw_components = row.get("components") or []
        components = tuple(str(component) for component in raw_components)
        return ResolvedScopedId(scoped_type, row["scoped_id"], components)

    def _find_rows(self, item_type: str, values: list[str], user_id: str) -> list[dict[str, Any]]:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT canonical_id, scoped_id, components
                FROM scoped_id
                WHERE user_id = %s
                  AND item_type = %s
                  AND (canonical_id = ANY(%s) OR scoped_id = ANY(%s))
                """,
                (user_id, item_type, values, values),
            )
            return cur.fetchall()


def _get_scoped_id_type(item_type: str, pattern: str | None = None) -> ScopedIdType:
    if not isinstance(item_type, str) or not item_type.strip():
        raise ValueError("item_type is required for scoped ID operations")
    item_type = item_type.strip()
    scoped_type = SCOPED_ID_TYPES.get(item_type)
    if scoped_type is None:
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError(f"Unknown scoped ID type: {item_type}")
        scoped_type = ScopedIdType(name=item_type, pattern=pattern)
        SCOPED_ID_TYPES[item_type] = scoped_type
    elif pattern is not None and scoped_type.pattern != pattern:
        raise ValueError(f"Pattern does not match registered scoped ID type: {item_type}")
    return scoped_type


def _normalize_values(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(
        value.strip()
        for value in values
        if isinstance(value, str) and value.strip()
    ))


def _require_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id is required for scoped ID operations")
    return user_id.strip()


