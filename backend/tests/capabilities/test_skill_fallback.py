from types import SimpleNamespace

import capabilities.discovery.capability_discovery as capability_discovery


def test_skill_discovery_falls_back_to_top_active_skills_when_embeddings_are_unavailable(monkeypatch) -> None:
    fallback_skills = [
        SimpleNamespace(name="first_skill", description="First", instructions="First guidance."),
        SimpleNamespace(name="second_skill", description="Second", instructions="Second guidance."),
    ]

    class Repository:
        def list_skills(self, **kwargs):
            assert "query_embedding" not in kwargs
            return fallback_skills

    monkeypatch.setattr(capability_discovery, "get_skill_repo", lambda: Repository())

    result = capability_discovery._discover_skills(None)

    assert [skill.name for skill in result] == ["first_skill", "second_skill"]


def test_skill_discovery_falls_back_to_top_active_skills_when_no_semantic_match(monkeypatch) -> None:
    fallback_skill = SimpleNamespace(
        name="fallback_skill",
        description="Fallback",
        instructions="Fallback guidance.",
    )

    class Repository:
        def list_skills(self, **kwargs):
            if kwargs.get("query_embedding") is not None:
                return []
            return [fallback_skill]

    monkeypatch.setattr(capability_discovery, "get_skill_repo", lambda: Repository())

    result = capability_discovery._discover_skills([0.1, 0.2])

    assert [skill.name for skill in result] == ["fallback_skill"]
