BEGIN;

-- Tool definitions now supply the message; the execution phase is generic.
-- Keep the stored message, lifecycle, cursor, and snapshot unchanged.
UPDATE agent_state SET progress_phase = 'tools'
WHERE progress_phase IN ('search', 'fetch', 'checkpoint', 'gathering');

COMMIT;
