#!/bin/sh
set -eu

for database in temporal temporal_visibility; do
    schema=temporal
    if [ "$database" = temporal_visibility ]; then schema=visibility; fi
    # setup-schema only creates version tables and never lowers an existing version.
    temporal-sql-tool --plugin postgres12 --ep "$SQL_HOST" -p "$SQL_PORT" \
        -u "$SQL_USER" --db "$database" setup-schema -v 0.0
    temporal-sql-tool --plugin postgres12 --ep "$SQL_HOST" -p "$SQL_PORT" \
        -u "$SQL_USER" --db "$database" update-schema \
        -d "/etc/temporal/schema/postgresql/v12/$schema/versioned"
done
