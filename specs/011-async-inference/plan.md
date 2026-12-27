# Plan
Use worker threads for blocking files, hashing, SQLite, GPU status and report reconstruction. Build dashboard data once when requested. Wake the durable archive worker on insert. Preserve timed recovery and the bounded merge wait. Review postprocessing for independent work.
Compare real GPU runs on identical photos with isolated storage. Verify identical report hashes, lower median latency and lower loop stalls. Run all photo cases for new and reopened inspections and the review suite before release.
