#!/bin/sh
set -eu

# Run on every setup, not just when PostgreSQL creates its data volume.
psql -X -v ON_ERROR_STOP=1 \
    -v temporal_user="$TEMPORAL_DB_USER" \
    -v temporal_password="$TEMPORAL_DB_PASSWORD" <<'SQL'
SELECT format('CREATE ROLE %I LOGIN PASSWORD %L', :'temporal_user', :'temporal_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'temporal_user')
\gexec

SELECT format('CREATE DATABASE %I OWNER %I', name, :'temporal_user')
FROM (VALUES ('temporal'), ('temporal_visibility')) AS databases(name)
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = name)
\gexec

-- Never take ownership of somebody else's existing databases.
SELECT datname, pg_get_userbyid(datdba) AS owner
FROM pg_database WHERE datname IN ('temporal', 'temporal_visibility');
SELECT count(*) = 2 AS ownership_ok
FROM pg_database
WHERE datname IN ('temporal', 'temporal_visibility')
AND pg_get_userbyid(datdba) = :'temporal_user'
\gset
\if :ownership_ok
\else
    \echo 'Temporal databases must be owned by the configured Temporal role'
    \quit 1
\endif
SQL

# Detect a changed password explicitly; never silently rotate an existing role.
PGUSER="$TEMPORAL_DB_USER" PGPASSWORD="$TEMPORAL_DB_PASSWORD" PGDATABASE=temporal \
    psql -X -v ON_ERROR_STOP=1 -c 'SELECT 1;'
