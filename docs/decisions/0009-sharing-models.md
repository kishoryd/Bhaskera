# 9. Share models through one gateway, in front of vLLM

## Decision

Other people use a model through the gateway, which checks their API key and limits and picks a chat server. Shared models
always run on vLLM. The gateway answers only its own machine unless it is started with another address.

## Why

- Chat servers come and go with their Slurm jobs. The gateway's address stays the same.
- Keys, limits and usage are handled in one place, and only a hash of each key is stored.
- vLLM answers many people at once and already speaks the OpenAI chat API, so existing programs work with it.
- vLLM needs its own PyTorch. It is installed in a separate environment, so updating one does not break the other.

## What it costs

- Only one gateway can run for a set of shared models, because it counts the limits in its own memory. If it stops, the API
  stops with it.
- There are two environments to update.
- Only the chat API is offered. Programs that need the Responses API can't connect.

See [`gateway.py`](../../src/bhaskera/launcher/gateway.py), [`share.py`](../../src/bhaskera/launcher/share.py) and
[Sharing a model](../sharing.md).
