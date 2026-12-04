BEGIN;

ALTER TABLE conversation ADD COLUMN next_message_index BIGINT NOT NULL DEFAULT 0;
ALTER TABLE conversation ADD COLUMN next_roundtrip_index BIGINT NOT NULL DEFAULT 0;
ALTER TABLE conversation_roundtrip ADD COLUMN next_message_sequence INTEGER NOT NULL DEFAULT 0;
ALTER TABLE conversation_message ADD COLUMN conversation_id UUID;
ALTER TABLE conversation_message ADD COLUMN message_index BIGINT;

WITH ordered AS (
    SELECT cm.id, rt.conversation_id,
           row_number() OVER (PARTITION BY rt.conversation_id
               ORDER BY rt.message_index, cm.sequence, cm.id) - 1 AS message_index
    FROM conversation_message cm
    JOIN conversation_roundtrip rt ON rt.id = cm.roundtrip_id
)
UPDATE conversation_message cm
SET conversation_id = ordered.conversation_id, message_index = ordered.message_index
FROM ordered WHERE cm.id = ordered.id;

UPDATE conversation c SET next_message_index = (
    SELECT COALESCE(MAX(cm.message_index) + 1, 0)
    FROM conversation_message cm WHERE cm.conversation_id = c.id
);
UPDATE conversation c SET next_roundtrip_index = (
    SELECT COALESCE(MAX(rt.message_index) + 1, 0)
    FROM conversation_roundtrip rt WHERE rt.conversation_id = c.id
);
UPDATE conversation_roundtrip rt SET next_message_sequence = (
    SELECT COALESCE(MAX(cm.sequence) + 1, 0)
    FROM conversation_message cm WHERE cm.roundtrip_id = rt.id
);

ALTER TABLE conversation_message ALTER COLUMN conversation_id SET NOT NULL;
ALTER TABLE conversation_message ALTER COLUMN message_index SET NOT NULL;
ALTER TABLE conversation_roundtrip ADD CONSTRAINT conversation_roundtrip_owner UNIQUE (id, conversation_id);
ALTER TABLE conversation_message ADD CONSTRAINT conversation_message_owner
    FOREIGN KEY (roundtrip_id, conversation_id)
    REFERENCES conversation_roundtrip (id, conversation_id) ON DELETE CASCADE;
CREATE UNIQUE INDEX conversation_message_global_index ON conversation_message (conversation_id, message_index);

CREATE TABLE agent_state (
    id UUID PRIMARY KEY,
    roundtrip_id UUID UNIQUE REFERENCES conversation_roundtrip(id) ON DELETE CASCADE,
    parent_state_id UUID REFERENCES agent_state(id) ON DELETE CASCADE,
    agent_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    message_cursor BIGINT NOT NULL DEFAULT -1 CHECK (message_cursor >= -1),
    progress_phase TEXT NOT NULL,
    progress_message TEXT NOT NULL,
    revision BIGINT NOT NULL CHECK (revision > 0),
    snapshot JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK ((roundtrip_id IS NOT NULL) <> (parent_state_id IS NOT NULL)),
    CHECK (parent_state_id IS DISTINCT FROM id)
);
CREATE INDEX agent_state_parent ON agent_state(parent_state_id);
CREATE INDEX agent_state_lifecycle ON agent_state(status, updated_at);

COMMIT;
