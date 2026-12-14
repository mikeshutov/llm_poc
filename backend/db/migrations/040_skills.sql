CREATE TABLE IF NOT EXISTS skills (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    description TEXT NOT NULL DEFAULT '',
    instructions TEXT NOT NULL,
    skill_embedding vector(1536),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT skills_name_not_blank CHECK (BTRIM(name) <> ''),
    CONSTRAINT skills_version_positive CHECK (version > 0),
    CONSTRAINT skills_instructions_not_blank CHECK (BTRIM(instructions) <> ''),
    CONSTRAINT skills_metadata_object CHECK (jsonb_typeof(metadata) = 'object'),
    CONSTRAINT skills_name_key UNIQUE (name)
);

CREATE INDEX IF NOT EXISTS idx_skills_active ON skills(is_active);
CREATE INDEX IF NOT EXISTS idx_skills_skill_embedding
    ON skills USING ivfflat (skill_embedding vector_cosine_ops) WITH (lists = 100);
