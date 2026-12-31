from __future__ import annotations

from uuid import uuid4

from retrieval.evidence import EvidenceView
from capabilities.registry.repository.evidence_repository import EvidenceRepository
from common.scoped_ids import (
    ITEM_TYPE_EVIDENCE,
    ScopedIdType,
    ScopedIdRepository,
    register_scoped_id_type,
)


def test_get_by_ids_reads_canonical_evidence_views(database_connection_factory) -> None:
    evidence_id = uuid4()
    row = {
        "id": evidence_id,
        "summary": "A product.",
        "source": "catalog",
        "type": "product_results",
        "data": {
            "item_id": "product-1",
            "title": "Product",
            "urls": [{"url": "https://example.com", "url_type": "website"}],
        },
        "metadata": {"price": 25.0},
    }
    connection, cursor = database_connection_factory()
    cursor.fetchall.side_effect = [
        [{"canonical_id": str(evidence_id), "scoped_id": str(evidence_id)}],
        [{"payload": {"evidence": [row]}}],
    ]
    repository = EvidenceRepository(conn=connection)

    evidence_by_id = repository.get_by_ids(
        [str(evidence_id), "not-a-uuid", str(evidence_id)],
        user_id="user-1",
    )

    assert "FROM conversation_message" in cursor.execute.call_args.args[0]
    assert "jsonb_each" not in cursor.execute.call_args.args[0]
    assert "JOIN conversation_roundtrip" in cursor.execute.call_args.args[0]
    assert "c.user_id" in cursor.execute.call_args.args[0]
    assert cursor.execute.call_args.args[1] == ("tool_result", "user-1", "user-1")
    assert evidence_by_id == {
        str(evidence_id): EvidenceView(
            id=evidence_id,
            summary="A product.",
            source="catalog",
        type="product_results",
        metadata={"price": 25.0},
        data={
            "item_id": "product-1",
            "title": "Product",
            "urls": [{"url": "https://example.com", "url_type": "website"}],
        })
    }


def test_scoped_id_is_created_once_and_reused(database_connection_factory) -> None:
    canonical_id = uuid4()
    connection, cursor = database_connection_factory()
    cursor.fetchone.side_effect = [
        {"canonical_id": str(canonical_id), "scoped_id": "c42_r8_e1"},
    ]
    repository = ScopedIdRepository(conn=connection)

    assert repository.ensure_scoped_ids(
        ITEM_TYPE_EVIDENCE,
        [str(canonical_id)],
        parameters=[[42, 8, 1]],
        user_id="user-1",
    ) == {
        str(canonical_id): "c42_r8_e1",
    }

    cursor.fetchall.return_value = [
        {"canonical_id": str(canonical_id), "scoped_id": "c42_r8_e1"},
    ]
    assert repository.ensure_scoped_ids(
        ITEM_TYPE_EVIDENCE,
        [str(canonical_id)],
        parameters=[[42, 8, 1]],
        user_id="user-1",
    ) == {
        str(canonical_id): "c42_r8_e1",
    }


def test_scoped_id_resolution_is_user_and_type_scoped(database_connection_factory) -> None:
    canonical_id = uuid4()
    connection, cursor = database_connection_factory(
        rows=[{"scoped_id": "c42_r8_e1", "canonical_id": str(canonical_id)}]
    )
    repository = ScopedIdRepository(conn=connection)

    assert repository.resolve_to_canonical(
        ITEM_TYPE_EVIDENCE,
        ["c42_r8_e1", str(canonical_id)],
        user_id="user-1",
    ) == {
        "c42_r8_e1": str(canonical_id),
        str(canonical_id): str(canonical_id),
    }
    assert cursor.execute.call_args.args[1] == (
        "user-1",
        ITEM_TYPE_EVIDENCE,
        ["c42_r8_e1", str(canonical_id)],
        ["c42_r8_e1", str(canonical_id)],
    )


def test_scoped_id_resolution_to_id_supports_canonical_value(database_connection_factory) -> None:
    canonical_id = uuid4()
    connection, cursor = database_connection_factory(
        rows=[{"canonical_id": str(canonical_id), "scoped_id": "c42_r8_e1"}]
    )
    repository = ScopedIdRepository(conn=connection)

    assert repository.resolve_to_scoped_id(
        ITEM_TYPE_EVIDENCE,
        [str(canonical_id)],
        user_id="user-1",
    ) == {
        str(canonical_id): "c42_r8_e1",
    }


def test_evidence_resolution_requires_user_id(database_connection_factory) -> None:
    connection, _ = database_connection_factory()
    repository = ScopedIdRepository(conn=connection)

    try:
        repository.resolve_to_canonical(ITEM_TYPE_EVIDENCE, ["c42_r8_e1"], user_id="")
    except ValueError as exc:
        assert str(exc) == "user_id is required for scoped ID operations"
    else:
        raise AssertionError("Expected evidence resolution to require a user ID")


def test_scoped_id_types_can_register_their_own_pattern(database_connection_factory) -> None:
    register_scoped_id_type(ScopedIdType(name="asset", pattern="a{}_i{}"))
    connection, cursor = database_connection_factory()
    cursor.fetchone.return_value = {"canonical_id": "asset-1", "scoped_id": "a42_i1"}
    repository = ScopedIdRepository(conn=connection)

    assert repository.ensure_scoped_ids(
        "asset",
        ["asset-1"],
        parameters=[[42, 1]],
        user_id="user-1",
    ) == {"asset-1": "a42_i1"}


