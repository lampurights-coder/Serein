# Resolve contradictory rear body masks before damage assignment

## User story
When several labels cover the same hatch, a reviewer wants the dent and scratch on the hatch to select the trunk lid and a separate bumper scratch to stay on the bumper.

## Requirements
- FR1. Where SAM supplies competing rear bumpers, prefer the distinct, higher confidence bumper supported by YOLO when the broad alternative also swallows the trunk. Never infer an unseen part.
- FR2. A plate-bearing trunk lid can defeat an unsupported duplicate quarter panel only when the panel is nearly contained, covers the same plate and has weaker evidence. Preserve a separate or independently supported quarter panel.
- FR3. Use the same evidence on fresh and saved inspections. Keep raw masks, damage pixels and history intact. Do not change model thresholds, damage rules, UI or API.
- FR4. Ambiguous evidence, absent corroboration, and genuine neighboring parts must not trigger speculative corrections.

## Acceptance
On 059326.jpg the two dent observations displayed together and the scratch beside the taillight belong to the trunk lid. The lower scratch stays on the narrower rear bumper. Inspect the actual masks. Protect 005165, 004197, 040493, 016540 and 014524 on both paths. Review any changes during historical replay.
