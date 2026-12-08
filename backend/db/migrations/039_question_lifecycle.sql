BEGIN;

ALTER TABLE agent_question DROP CONSTRAINT IF EXISTS agent_question_status_check;
ALTER TABLE agent_question DROP CONSTRAINT IF EXISTS agent_question_check;

UPDATE agent_question
SET status = 'asked'
WHERE status = 'pending';

ALTER TABLE agent_question ALTER COLUMN status SET DEFAULT 'asked';

ALTER TABLE agent_question ADD CONSTRAINT agent_question_status_check
    CHECK (status IN ('asked', 'answered', 'processed', 'cancelled'));

ALTER TABLE agent_question ADD CONSTRAINT agent_question_answer_state_check
    CHECK (
        (status = 'asked' AND answer IS NULL AND answer_message_id IS NULL AND answered_at IS NULL)
        OR (status IN ('answered', 'processed') AND answer IS NOT NULL AND answered_at IS NOT NULL)
        OR (status = 'cancelled' AND answer IS NULL AND answer_message_id IS NULL AND answered_at IS NULL)
    );

COMMIT;
