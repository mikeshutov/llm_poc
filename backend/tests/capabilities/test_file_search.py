from capabilities.tools.workspace import files as workspace_files


def test_file_search_uses_embedding_search_for_uploaded_files(monkeypatch):
    captured = {}

    class ChunkRepository:
        def search_assets(self, **kwargs):
            captured.update(kwargs)
            return [{
                "asset_id": "file-id",
                "asset_name": "research.pdf",
                "mime_type": "application/pdf",
                "content": "The relevant finding.",
                "storage_path": None,
                "url": None,
            }]

    monkeypatch.setattr(workspace_files, "AssetChunkRepository", ChunkRepository)
    monkeypatch.setattr(workspace_files, "embed_text", lambda query: [0.1, 0.2])

    result = workspace_files.file_search.invoke({
        "query": "relevant finding",
        "scope": "uploaded",
    })

    assert captured["query_embedding"] == [0.1, 0.2]
    assert captured["asset_type"] == "file"
    assert captured["origin"] == "uploaded"
    assert result.result["files"][0]["name"] == "research.pdf"
    assert result.result["files"][0]["content"] == "The relevant finding."
    assert result.evidence[0].summary == "The relevant finding."


def test_file_search_can_restrict_uploaded_embedding_search_to_an_asset(monkeypatch):
    captured = {}

    class ChunkRepository:
        def search_assets(self, **kwargs):
            captured.update(kwargs)
            return []

    monkeypatch.setattr(workspace_files, "AssetChunkRepository", ChunkRepository)
    monkeypatch.setattr(workspace_files, "embed_text", lambda _query: [0.3])

    workspace_files.file_search.invoke({
        "query": "specific passage",
        "asset_id": "12345678-1234-1234-1234-123456789012",
        "scope": "uploaded",
    })

    assert str(captured["asset_id"]) == "12345678-1234-1234-1234-123456789012"
