---
title: Simorgh relay
emoji: 📮
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
---

Receives results from the Simorgh volunteer app and opens them as pull requests on
[simorgh-inbox](https://huggingface.co/datasets/simorgh-lm/simorgh-inbox), so volunteers need no
Hugging Face account. Every result is public there and is checked by `volunteer/aggregate.py`
before it is used. Code: https://github.com/Persian-GPT/simorgh/tree/main/relay

Runs at https://simorgh-relay.onrender.com (Render free plan: Docker, root directory `relay/`, env `PORT=7860`).
It can also run as a Hugging Face Docker Space on a plan that allows one.

Owner setup: add a secret environment variable `HF_TOKEN` holding a fine-grained token that may only open pull
requests (discussion.write) on `simorgh-lm/simorgh-inbox`.
