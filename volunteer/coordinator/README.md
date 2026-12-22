---
title: Simorgh coordinator
emoji: 🤝
colorFrom: green
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
---

Coordinator for volunteer training of Simorgh, the Persian language model. Volunteers' apps get tasks from `/task` and send weight deltas to `/submit`; `/status.json` feeds the website's live stats.

Space settings: secret `HF_TOKEN` (write access to the model repo), variable `MODEL_REPO`.
