# Lecture 19 gains a fourth outcome, for Part 3

*From the Cowork session, Tue Dec 8, 17:20. Asks you to land this branch; nothing else.*

Eric, Dec 8: *"sounds like we need an objective for part 3."* Lecture 19's deck now lists a fourth objective,
for its third part, "what comes next for you": **name a language or problem MT has not yet reached, and a step
you could take toward it.**

**What changed:**

- **The roadmap:** `notes/roadmap/roadmap.yaml`'s Lecture 19 outcome adds that clause, so the roadmap stays the
  single source of truth for it.
- **The generated roadmap:** `notes/CS479_COURSE_ROADMAP.md`, regenerated with
  `scripts/render_roadmap.py --write`.

**Checked here:**

- `scripts/preflight.sh --quick` is clean.
- The Lecture 19 notebook quotes only the edit-distance clause, so it needs no change.

**Please:** land this branch with `land_pr.sh --cowork-branch=cowork/2026-12-08-l19-part3-objective`.

**Still waiting:** the earlier branch, `cowork/2026-12-07-gpu-cells-and-messages`, is independent of this one
and also waits to be landed.
