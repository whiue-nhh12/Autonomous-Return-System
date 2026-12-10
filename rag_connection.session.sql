CREATE ROLE ars_order_reader
    LOGIN PASSWORD 'reader_only'
    NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;

CREATE ROLE ars_app_writer
    LOGIN PASSWORD 'writer_only'
    NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;

GRANT CONNECT ON DATABASE automous_return
    TO ars_order_reader, ars_app_writer;