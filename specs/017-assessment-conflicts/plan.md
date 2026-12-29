# Implementation plan

Use the existing Python assessment service. Compare eligible exterior panel masks with mutual coverage of at least 90 percent. Offer the original photo, conflict outlines, IDs, and exact alternative scoring inputs. Validate against a fresh preview. Rebuild canonical ownership, apply supported provisional moves, then validate scores. Persist links and a reversible merged_into alias with conditional MinIO writes using the pending-job protocol. Render one group in both the assessment and comparison viewers. Preserve original pixel spans and SQLite evidence.

Check the 3090 photo suite, unit tests, saved images, a private test prefix and the browser. No extra VLM calls, new containers or changes to training or inference.
