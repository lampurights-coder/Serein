# Serein comparison validation

The RTX 3090 source tree is `/home/talie/arshia/Serein`. The implementation
uses the existing model references and current GPU worker entry point.

## Verified

- 76 offline tests passed. The suite covers exact overlap, side preservation,
  per-target review responses, durable attempt claims, timeouts, budget
  reservations, receipt reconciliation, and grouped evaluation.
- The live entry point imported and published the v3 and legacy route definitions
  in the existing Python environment with the server lifespan inactive.
- A temporary loopback fixture served the comparison page and selected PNG.
  Reopening an identical upload reused the first fake reply. A deliberate
  reanalysis added one reply and history row. Replaying the action key added zero.
  The two fake dispatches produced no actual payments.
- The live process remained PID 1878. Its LAN health endpoint responded,
  and the file inventory hash over the model paths, sizes, inodes and timestamps
  matched before and after. `models` still points to the existing HDD directory.
- The models expose 21 SAM prompts and 44 raw YOLO labels, equivalent to 27 part
  families after the existing side and alias normalization.

## Commands

```sh
cd /home/talie/arshia/Serein
SEREIN_REVIEW_TEST_MODE=offline /conda/custom/env/sam/bin/python -B -m pytest -q tests/review -p no:cacheprovider
node --check web/comparison.js
systemctl --user show serein -p ActiveState -p MainPID
find -L models -type f -printf '%P %s %i %T@\n' | sort | sha256sum
```

Live-only validation still includes real-image parity for the resident pass,
independent geometry and accuracy evaluation, and provider interoperability and
billing evidence. New APIs are disabled in the active process. No additional
GPU process was started. The graphify executable is absent from this host.

## Live local-only follow-up

The comparison is now enabled on the existing LAN service. The worker was
restarted using the same GPU engines. The live test reprocessed 010937.jpg
without a Luna request. It found three visible part instances. Both damage
specialists supported the main broken-headlight mask. Its measured overlap
with the headlight was 96.2%. Part, damage and intersection PNGs were opened
and visually checked for finding F19. The selected photo took 392 ms in the
existing local inference pipeline. This is one live sample.

Startup testing caught and fixed companion-schema initialization. The
ownership tests now cover a dominant part with a nested competing part mask.
The offline suite passed 79 tests. The method revision creates a new snapshot,
preserving results from the first geometry version. The model inventory remained
identical and external review remains disabled.
