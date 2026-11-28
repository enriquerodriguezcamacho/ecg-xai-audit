---
name: milestone-handoff
description: Close the current milestone - run its verification, update docs/dev/PROGRESS.md with results and decisions, and commit. Use at the end of every milestone session.
disable-model-invocation: true
argument-hint: "[milestone id, e.g. M7]"
---
# Milestone handoff

Milestone: $ARGUMENTS

1. Run the milestone's verification command from docs/MILESTONES.md exactly; paste the command and its output.
   If it fails, stop: do not mark the milestone as done in docs/dev/PROGRESS.md.
2. Run `make lint && make test`; paste the last lines.
3. Update docs/dev/PROGRESS.md using its template sections:
   - Status line for the milestone (done / partial with reason); gate and tier checkboxes; rubric coverage rows.
   - What changed (files, max 10 bullets); key numbers with the split name (val_a, probe_val, ...); decisions and why;
     deviations from SPEC or PREREGISTRATION (each with a one-line justification); subagent verdicts; open issues;
     the exact next milestone id.
   - Running jobs and artefact locations (run_ids, checkpoint paths, hashes).
4. If a decision changes the spec, add it to docs/decisions.md with date and reason (do not edit SPEC silently).
5. `git add -A && git commit -m "M<k>: <summary>"`; show `git log -1 --stat`.
6. Tell the user to run `/clear` and paste the next milestone's kickoff prompt in plan mode.
