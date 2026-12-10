-- Durable audit history for committed return/refund business transitions.
-- Apply through the deployment migration process.

CREATE TABLE audit_events (
    id UUID PRIMARY KEY,
    trace_id UUID,
    actor_id UUID,
    action VARCHAR(128) NOT NULL,
    entity_type VARCHAR(64) NOT NULL,
    entity_id UUID NOT NULL,
    before_state JSON NOT NULL DEFAULT '{}',
    after_state JSON NOT NULL DEFAULT '{}',
    details JSON NOT NULL DEFAULT '{}',
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX ix_audit_events_trace_id ON audit_events (trace_id);
CREATE INDEX ix_audit_events_entity
    ON audit_events (entity_type, entity_id, occurred_at);
CREATE INDEX ix_audit_events_action_occurred
    ON audit_events (action, occurred_at);
