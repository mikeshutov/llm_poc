-- Collapse stage-specific model configuration into one conversation override.
CREATE TABLE IF NOT EXISTS conversation_model_default (
    conversation_id UUID PRIMARY KEY REFERENCES conversation(id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT conversation_model_default_provider_not_blank CHECK (BTRIM(provider) <> ''),
    CONSTRAINT conversation_model_default_model_not_blank CHECK (BTRIM(model) <> '')
);

INSERT INTO conversation_model_default (conversation_id, provider, model)
SELECT conversation_id, provider, model
FROM conversation_model_config
WHERE agent = 'main_agent' AND stage = 'planner'
ON CONFLICT (conversation_id) DO NOTHING;

ALTER TABLE user_profile
    ADD COLUMN IF NOT EXISTS default_model_provider TEXT,
    ADD COLUMN IF NOT EXISTS default_model TEXT;

ALTER TABLE conversation_roundtrip
    ADD COLUMN IF NOT EXISTS model_provider TEXT,
    ADD COLUMN IF NOT EXISTS model TEXT;

UPDATE conversation_roundtrip
SET model_provider = COALESCE(
        metadata #>> '{resolved_model_config,main_agent,planner,provider}',
        metadata ->> 'provider',
        'openai'
    ),
    model = COALESCE(
        metadata #>> '{resolved_model_config,main_agent,planner,model}',
        metadata ->> 'model',
        'gpt-5.6-luna'
    )
WHERE model IS NULL;

DROP TABLE IF EXISTS conversation_model_config;
DROP TABLE IF EXISTS agent_model_config;
