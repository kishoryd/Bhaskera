# Sharing a model

By default a chat server answers only the person who started it. With `--share` and the gateway, other people can use the
model too, each with their own API key. Programs talk to it the way they talk to the OpenAI chat API.

```
people and programs ──HTTPS + API key──▶ gateway ──▶ chat server (job 1)
                                                └──▶ chat server (job 2)
```

## Set it up

1. Start the model under a name. Start it twice to have two servers behind the same name.

   ```bash
   ./submit.sh serve --run my-model@champion --engine vllm --share helpdesk
   ```

2. Give someone access. The key is printed once.

   ```bash
   bhaskera-gateway users add asha --label laptop
   ```

3. Try it on your own machine first. Without `--host`, the gateway answers only programs on the machine it runs on.

   ```bash
   bhaskera-gateway run --port 8443
   ```

4. Open it to others with a certificate for the machine's name.

   ```bash
   bhaskera-gateway run --host 0.0.0.0 --port 8443 --cert cert.pem --key key.pem
   ```

Run the gateway as the user who starts the models, on a machine that can reach the compute nodes. Run one gateway at a time,
because it counts the limits in its own memory.

## From the dashboard

The same steps are on the dashboard:

1. **Inference → Start inference:** under **How will you use it?**, choose **Share with API keys** and type the name they will use, for example `helpdesk`.
2. **API access → Add person:** give a name, and change the limits if you need to. Copy the key now, because it is shown once.
3. **API access → Start gateway**, in the bar at the top: this gateway answers only programs on the machine it runs on, so you can try the model
   before anyone else uses it. To open it to others, use the command in step 4 above.

To use the API from your laptop, run the command that `bhaskera-dashboard ray --info` prints. It opens the dashboard and the API together,
so your programs can use `http://localhost:8443/v1`. The gateway may run on any login node. **Stop gateway** on the page, or `bhaskera-gateway stop`, stops it from whichever one you are on.

Several people can share one cluster account. They all run the same command and get the same dashboard, which stays open when the person who
started it leaves. It stops after 30 minutes without use, or with `bhaskera-dashboard ray --stop`. Give each person their own API key.

Select a person to change their limits, switch them off, or create, replace and revoke their keys. The page also shows which
servers are answering, how much each person has used, example code for connecting, and recent changes.

## Use it

```python
import os
from openai import OpenAI

client = OpenAI(base_url="https://<gateway address>:8443/v1", api_key=os.environ["EXAAI_API_KEY"])
answer = client.chat.completions.create(model="helpdesk", messages=[{"role": "user", "content": "Hello"}])
```

`client.models.list()` shows the models a key can use. Streaming works with `stream=True`.

Any program that accepts an OpenAI address and key can use the model: give it the address ending in `/v1`, the key, and the shared
name as the model. Coding assistants also need tool calls, so give their model a long context.

Shared models run on vLLM. They support:

- chat and streaming
- tool calls, if the model was trained for them
- structured answers (`response_format`) and token counts (`usage`)
- pictures inside the request as `data:` URLs, if the model reads pictures
- answers up to 16384 tokens, or `--max-new-tokens-cap`

The way a model writes tool calls is read from its chat template. If that is wrong for your model, name a vLLM parser with `--tool-parser`.
Thinking is off unless the request asks for it with `chat_template_kwargs: {"enable_thinking": true}`. The answer then has the thinking in
its own field, `reasoning`, next to `content`. A model that always thinks, such as Muse Glimmer, thinks briefly when it is not asked to.
How a model marks its thinking is read from its chat template too; `--reasoning-parser` names another vLLM parser, and `none` leaves it in the text.
Only the chat API is offered: no embeddings, no Responses API, no plain text completion.

## API keys

| Rule | How it works |
|---|---|
| Shown once | Only a SHA-256 hash is stored. A lost key is replaced, not recovered. |
| One key per use | Give each laptop, website or program its own key with `--label`. |
| Expiry | 90 days unless `--days` says otherwise. |
| Least access | `--models` limits a key to some models, `--from` to some networks. |
| Rotation | `keys rotate <key id>` prints a new key; the old one works for 24 more hours. |
| Leaked key | `keys revoke <key id>` stops it from the next request on. |
| Record | `bhaskera-gateway audit` shows who changed what and when. |

```bash
bhaskera-gateway keys create asha --label website --models helpdesk --from 10.0.0.0/8
bhaskera-gateway keys list
bhaskera-gateway users off asha        # stops all of a person's keys; `on` brings them back
```

Keep keys in an environment variable or a secret store, never in code or in a shared file.

## Limits

Limits belong to a person, so a second key does not give more. `0` means no limit.

| Option | Limits | For a new person |
|---|---|---|
| `--rpm` | requests per minute | 60 |
| `--concurrent` | requests at the same time | 4 |
| `--tpm` | tokens per minute | no limit |
| `--tokens-per-day` | tokens per day | no limit |

```bash
bhaskera-gateway users set asha --rpm 120 --tpm 20000 --tokens-per-day 500000
bhaskera-gateway usage --days 7
```

Tokens are those of the question and the answer together. A long conversation is sent again with every question, so it counts each time.

Over a limit, the answer is error 429 with a `Retry-After` header. The OpenAI client waits and tries again by itself.
The usage file keeps who asked, which model, how many tokens and how long it took. Questions and answers are not kept.

## Several models

Start each model under its own name, for example `helpdesk` and `coder`. One gateway and one key serve them all: the `model` in a request
decides which one answers. A person can use every shared model unless you limit their models.

Give two servers the same name only when they run the same model.

## More requests

| To | Do this | Dashboard |
|---|---|---|
| Use every GPU of a node | `--gpus 2` runs a copy of the model on each of 2 GPUs | **GPUs per node** |
| Use more nodes | Start the same command again with the same `--share` name. Each job is one more server | **Servers** |
| Serve a model too large for one node | `--nodes 2` splits one copy over the nodes | **Nodes** |
| Recover from a crash | `--auto-restart` starts the server again for the time it had left, at most twice | **Restart automatically** |

A server you stop, or whose time is up, is not started again.

## Several servers

- A new request goes to the server with the fewest answers in progress.
- Servers are checked every 5 seconds. One that stops answering is left out until it answers again.
- If a server cannot be reached, the request goes to another one. An answer that has already begun is not repeated.
- When all servers are full, requests wait in line for up to a minute.
- A job in its last five minutes gets no new requests while another server is running. Start the next job before the last one ends.

`bhaskera-gateway servers` lists the servers running now.

## Watch how it is doing

The dashboard's **Monitoring** page shows how the shared models are doing. Choose a model, a person and a period at the top.
On the command line, `bhaskera-gateway monitor` prints the same numbers.

| Shown | What it tells you |
|---|---|
| Requests | How many were answered, turned away (over a limit, or not valid) or failed |
| Time to the first word | How long people wait before a streamed answer begins |
| Time for the whole answer | From the question to the last word |
| Chat servers now | Requests being answered, requests waiting, and how much of the GPU cache is in use |
| Last requests | Who asked which model, how long it took and how it ended |

*Typical* is the middle value: half of the answers were faster. *Slowest 5%* is the time that the slowest answers take or exceed.

A warning appears at the top when something needs you: a server does not answer, more than 5% of the requests failed in the last 15 minutes,
requests wait while the GPU cache is full, the last server of a model stops within an hour, or a key expires within a week.

```bash
bhaskera-gateway monitor --period week --model helpdesk
bhaskera-gateway monitor --period hour --requests 20
```

## Errors

| Status | Meaning |
|---|---|
| 401 | The key is missing, unknown, expired or revoked. |
| 403 | Access is switched off, or the key is used from another network. |
| 404 | No such model, or the key does not cover it. |
| 429 | Over a limit. |
| 502, 504 | The model server stopped or took too long. |
| 503 | The model is not running, or all servers are busy. |

Every answer has an `x-request-id`. The same id is in the usage file and the gateway's output.
