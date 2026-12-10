-- Add tenant ownership to RAG source records. Existing rows intentionally stay
-- NULL until an operator maps each document to its verified merchant.
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS merchant_id VARCHAR(255);

CREATE INDEX IF NOT EXISTS ix_documents_merchant_id
    ON documents (merchant_id);

-- Graph storage is optional, so apply this part only if its table already exists.
DO $$
BEGIN
    IF to_regclass('public.graph_chunks') IS NOT NULL THEN
        EXECUTE 'ALTER TABLE public.graph_chunks ADD COLUMN IF NOT EXISTS merchant_id VARCHAR(255)';
        EXECUTE 'CREATE INDEX IF NOT EXISTS ix_graph_chunks_merchant_id ON public.graph_chunks (merchant_id)';
    END IF;
END
$$;
