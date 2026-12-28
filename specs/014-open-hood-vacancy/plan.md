# Plan

Work in the Serein Python checkout on the 3090. Use NumPy and the existing geometry in src/serein/matching/missing.py. Check each missing component before labels are discarded and guard recovery from evidence. Apply the same test to standalone report crops. Keep API schemas, thresholds, model weights and original inspection data intact.

Run the new case against the original implementation first. Then run the photo suite, review suite and a fresh local inspection. Verify the original inspection again through the report reader.
