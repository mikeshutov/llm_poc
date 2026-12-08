<<<<<<< HEAD
BEGIN;

=======
>>>>>>> 19d69d23 (questions endpoints and tooling)
ALTER TABLE conversation_roundtrip
    DROP CONSTRAINT IF EXISTS conversation_roundtrip_status_check;

ALTER TABLE conversation_roundtrip
    ADD CONSTRAINT conversation_roundtrip_status_check
    CHECK (status IN ('pending', 'waiting_for_input', 'completed'));
<<<<<<< HEAD

ALTER TABLE agent_question DROP CONSTRAINT IF EXISTS agent_question_status_check;
ALTER TABLE agent_question DROP CONSTRAINT IF EXISTS agent_question_check;
DROP INDEX IF EXISTS agent_question_request;
ALTER TABLE agent_question DROP COLUMN IF EXISTS request_id;

ALTER TABLE agent_question ALTER COLUMN status SET DEFAULT 'pending';

ALTER TABLE agent_question ADD CONSTRAINT agent_question_status_check
    CHECK (status IN ('pending', 'answered', 'processed', 'cancelled'));

ALTER TABLE agent_question ADD CONSTRAINT agent_question_answer_state_check
    CHECK (
        (status = 'pending' AND answer IS NULL AND answer_message_id IS NULL AND answered_at IS NULL)
        OR (status IN ('answered', 'processed') AND answer IS NOT NULL AND answered_at IS NOT NULL)
        OR (status = 'cancelled' AND answer IS NULL AND answer_message_id IS NULL AND answered_at IS NULL)
    );

COMMIT;
=======
>>>>>>> 19d69d23 (questions endpoints and tooling)
