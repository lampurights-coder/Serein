# Archive layout tasks

- [x] T001 Define the flat archive contract and back up legacy objects.
- [x] T002 Write and read numeric part and damage segments.
- [x] T003 Test numerical round trips, retry, fallback and photo regressions.
- [x] T004 Migrate old archives and verify the supplied inspection and a new upload.

## Verification

The requested 030551.jpg archive contains one image, 19 part JSON files and 25 damage JSON files. Every damage segment decoded to the original stored mask. All 11 sampled image and tile responses matched their pre-migration bytes. All 133 automated tests passed, including 12 photo regressions.

Migrated all three existing archives. A fresh upload also produced the flat layout. Retained verified legacy backups on the 3090 before removing the superseded objects from MinIO.
