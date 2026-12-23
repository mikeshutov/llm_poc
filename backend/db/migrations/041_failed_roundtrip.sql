BEGIN;

ALTER TABLE conversation_roundtrip
    DROP CONSTRAINT IF EXISTS conversation_roundtrip_status_check;

ALTER TABLE conversation_roundtrip
    ADD CONSTRAINT conversation_roundtrip_status_check
    CHECK (status IN ('pending', 'waiting_for_input', 'completed', 'failed'));

COMMIT;
