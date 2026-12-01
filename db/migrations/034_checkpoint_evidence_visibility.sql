ALTER TABLE conversation_message
    ADD COLUMN IF NOT EXISTS visible_evidence_ids TEXT[];

DROP INDEX IF EXISTS idx_conversation_message_uncompacted_context;

ALTER TABLE conversation_message DROP COLUMN IF EXISTS compacted;
