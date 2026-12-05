BEGIN;

ALTER TABLE agent_state DROP CONSTRAINT agent_state_status_check;
ALTER TABLE agent_state ADD CONSTRAINT agent_state_status_check
    CHECK (status IN ('pending', 'running', 'waiting_for_input', 'completed', 'failed'));

CREATE TABLE agent_question (
    id UUID PRIMARY KEY,
    agent_state_id UUID NOT NULL REFERENCES agent_state(id) ON DELETE CASCADE,
    request_id UUID NOT NULL,
    question TEXT NOT NULL CHECK (length(btrim(question)) > 0),
    choices TEXT[] CHECK (
        choices IS NULL OR (
            array_ndims(choices) = 1 AND cardinality(choices) > 0
            AND array_position(choices, NULL) IS NULL
        )
    ),
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'answered', 'cancelled')),
    answer TEXT CHECK (answer IS NULL OR length(btrim(answer)) > 0),
    answer_message_id UUID REFERENCES conversation_message(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    answered_at TIMESTAMPTZ,
    CHECK (
        (status = 'answered' AND answer IS NOT NULL AND answered_at IS NOT NULL)
        OR (status IN ('pending', 'cancelled') AND answer IS NULL
            AND answer_message_id IS NULL AND answered_at IS NULL)
    )
);
CREATE INDEX agent_question_owner_status ON agent_question(agent_state_id, status, created_at, id);
CREATE INDEX agent_question_request ON agent_question(request_id);

COMMIT;
