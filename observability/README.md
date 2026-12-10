# Application logging

All Python application logs use one JSON-lines formatter and go to standard
output. The API configures logging during app creation. Standalone agent, RAG,
ingestion, and frontend entry points configure it when they start.

Environment options:

- `LOG_LEVEL=INFO` sets the minimum severity.
- `SERVICE_NAME=automous-return` sets the service label.
- `LOG_FILE=logs/runtime.jsonl` enables an optional rotating local file sink.
- `LOG_FILE_MAX_BYTES=10485760` and `LOG_FILE_BACKUP_COUNT=5` configure rotation.

Production deployments should collect stdout instead of writing application
logs to a container filesystem. The request middleware accepts a UUID in
`X-Request-ID`, creates one when missing or invalid, and returns it in the
response header. Search the emitted JSON by `trace_id` to follow an API request
through manager nodes, agents, and RAG retrieval. Internal idempotent
reevaluations use their own trace and carry `parent_trace_id` back to the HTTP
request.

Committed return/refund transitions also append an `audit_events` row in the
same PostgreSQL transaction as the business mutation. Apply
`backend/db/migrations/20261122_system_logging_audit_events.sql` before running
those mutation flows on an existing database. Audit rows omit free-text notes
and store only a SHA-256 fingerprint of idempotency keys.
