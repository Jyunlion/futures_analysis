---
name: tech-stack-choice
description: Rules for choosing the language or UI framework of a new part, tool or hot path. Use before adding one.
---

# Tech stack choice

Each project decides which language does which work, from what the project needs, and records it under Stack in the Project section. Starting points and setup are in `wf-init`.

- **Choose for efficiency.** For each kind of work (API, background jobs, data or AI, UI, CLI, scripts), weigh the speed and resource use it really needs, how much mature libraries already solve, how quickly it can be built, tested and fixed, and what it costs to run. Pick the best overall fit, not a habit or a benchmark winner.
- **Mix languages when it pays.** One project may combine several: write a hot path, a data or AI step, or a helper tool in the language that does it best and connect it to the rest, whenever that improves performance or saves work. Count the glue, toolchain and CI as part of the cost. A new language in the product is a major decision; a helper tool only needs its command in the Commands table.
- **UI default:** React + TypeScript + shadcn/ui + Tailwind CSS; use something else when the project clearly gains from it.
- **Architecture:** folder structure, modules, database and APIs follow `docs/architecture.md` (`wf-architecture`).
- **Design:** UI work follows the UX and visual direction in `docs/design.md` (`wf-design`) and the `frontend-design` skill. A first-time user completes the main task without help: guide with visual hierarchy and signifiers, not explanatory text.
