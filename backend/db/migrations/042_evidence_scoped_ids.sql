BEGIN;

CREATE TABLE IF NOT EXISTS scoped_id (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    item_type TEXT NOT NULL,
    scoped_id TEXT NOT NULL,
    canonical_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    components JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT scoped_id_value_not_empty CHECK (scoped_id <> ''),
    CONSTRAINT scoped_id_canonical_value_not_empty CHECK (canonical_id <> ''),
    CONSTRAINT scoped_id_user_type_canonical_key
        UNIQUE (user_id, item_type, canonical_id),
    CONSTRAINT scoped_id_user_type_scoped_key
        UNIQUE (user_id, item_type, scoped_id)
);

CREATE INDEX IF NOT EXISTS idx_scoped_id_user_type
    ON scoped_id(user_id, item_type);

COMMIT;
