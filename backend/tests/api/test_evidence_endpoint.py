from uuid import uuid4

from api.domains.evidence import router as evidence_router
from retrieval.evidence import EvidenceView


def test_evidence_endpoint_preserves_requested_order_and_omits_missing(monkeypatch) -> None:
    first = EvidenceView(id="c1_r1_e1", type="magic_card_results")
    second = EvidenceView(id="c1_r1_e2", type="magic_card_results")

    class FakeRepository:
        def get_by_ids(self, evidence_ids, *, user_id):
            assert user_id == "user-1"
            return {first.id: first, second.id: second}

    monkeypatch.setattr(evidence_router, "EvidenceRepository", FakeRepository)

    result = evidence_router.get_evidence(
        [second.id, "missing", first.id, second.id],
        user_id="user-1",
    )

    assert [item.id for item in result] == [second.id, first.id]
    assert all("canonical_id" not in item.model_dump(mode="json") for item in result)
