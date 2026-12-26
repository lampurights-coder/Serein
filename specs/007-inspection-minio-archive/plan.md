# Implementation plan

Use the existing SQLite archive queue and MinIO SDK. Replace each archived payload with one upright image and JSON records for parts and damage. A segment is a list of [y, x_start, x_end] runs, with x_end excluded. Keep original upload bytes in SQLite for the original-image endpoint. Rebuild existing tile responses from archived segments with the same rendering functions and fall back to SQLite when an archive is unavailable or differs from the current inspection.

Take a verified independent inventory of the old objects before requeueing legacy archives. Validate every new reference and compare existing outputs before deleting only the inventoried V1 keys. Keep the private legacy backup.
