# llm-home-lab-client

Node-side client for the llm-home-lab OpenAPI v1 contract.

- `contract/openapi-v1.json` is the only contract source for `contract_version` `"1"`. The node program reads it and never writes it.
- `src/llm_home_lab_client` loads the contract and runs the node service:
  - supervisor: starts the default llama.cpp engine, switches models through `POST /v1/node/switch`, stops the engine for a holder through `POST /v1/node/vacate`, and stops child engines by killing their process group;
  - proxy on `proxy.listen_host:proxy.listen_port` (`0.0.0.0:8081` in the example): public `/health`, and the node operations and engine passthrough behind one shared bearer token;
  - catalog and passive telemetry: scans `models.ini`, the GGUF cache, the Hugging Face cache, and splash's `/ready` and `/status`, reading the files in a worker thread so a slow disk does not hold requests; reads memory pressure, swap, and slot counts without blocking requests;
  - announce client: `POST /v1/nodes/announce` to the gateway at start and on each catalog change;
  - at service start, a bounded `brew upgrade` of only the formulae `node.brew_upgrade` names, off unless it names one.
- `node.toml` is a documentation example. Every host, path and command in it is a placeholder. The bearer token is not stored in it: `node.token_env` names the environment variable that holds it.

## When the node needs a token

The node refuses to start without a bearer token when `proxy.listen_host` is not a loopback address, such as `0.0.0.0` or a LAN address. It prints why and exits with status 1 before it listens on anything. Either:

- put the token in the environment variable that `node.token_env` names;
- listen on a loopback address (`127.0.0.1`, `::1` or `localhost`), where the node may start without a token; or
- set `allow_unauthenticated = true` in `[proxy]` to accept requests without a token on any address.

`allow_unauthenticated` defaults to `false` and takes only a TOML boolean. When the node runs without a token, every node operation and the engine passthrough are open to anyone who reaches the listen address, and the node logs a `WARNING` at start saying so. Without a token, it also announces itself to the gateway with no `Authorization` header.

## Generating the token

`just node-token` writes a random token to `~/.config/llm-home-lab-client/node.token` with mode 600. It prints the file's path, never the token. When the file is already there, it fails and leaves it as it is.

The node reads the token only from its environment, so pass the file's value when you start it:

    LLM_HOME_LAB_TOKEN="$(cat ~/.config/llm-home-lab-client/node.token)" uv run llm-home-lab-node --config /path/to/node.toml

The gateway needs the same value in its `LLM_HOME_LAB_NODE_TOKEN`. Generate the token once and copy it to the gateway and every node; a token generated separately on each does not match.

## Upgrading formulae at start

The node runs no `brew` command unless `node.brew_upgrade` names formulae. With a list such as `brew_upgrade = ["llama.cpp"]`, it runs `brew update`, then `brew upgrade --formula llama.cpp`, before it starts the default engine:

- `brew_timeout_s` bounds the two commands together. When it runs out, the node stops brew's whole process group and starts the engine anyway, as it does when brew fails.
- Homebrew may also upgrade what the named formulae depend on, and their outdated dependents, as `brew upgrade --help` describes.
- Each name starts with a letter or digit and holds only letters, digits and `@ + . _ / -`, so a tap-qualified name such as `homebrew/core/llama.cpp` works. Any other name, or a value that is not a list, stops the node at start with an error.

The engine, brew and the host commands the node runs, such as `sysctl`, get the node's environment without the variable `node.token_env` names, so none of them sees the bearer token.

## Running one Splash model in several ways

A `[engines.splash.profiles.<id>]` table in `node.toml` offers a second way to launch an installed Splash model, such as the same weights with a loop adapter, as a model of its own beside the ordinary one:

    [engines.splash.profiles.example-model-loop]
    base_model = "example-org/example-model-GGUF:Q4"
    command = ["splash", "serve", "--model", "{model_path}", "--served-model-name", "{model}", "--port", "{port}", "--loop-adapter", "/path/to/adapter", "--max-context", "128K", "--cache-dir", "/path/to/profile-cache"]
    required_files = ["/path/to/adapter/loop_adapter_mlx.safetensors"]

- `base_model` is the installed model's ID as `GET /v1/node/capabilities` lists it. `command` takes the same placeholders as an engine's command: `{model}` is the profile's ID and `{model_path}` is `base_model`.
- The catalog lists the profile under its own ID, without aliases. Its context window is the command's `--max-context`, and Splash's `maximum_context_tokens` while the profile is loaded.
- `weights_present` is true only when the base model's weights and every file in `required_files` are there. Otherwise a switch to the profile answers 412.
- A switch between the base model and a profile, or between two profiles, stops the Splash process and starts the other command. A profile that fails to start returns the node to the default engine and model.
- Splash's `/status` reports the base model's ID for every profile, so the node goes by what it launched: `active_model` is the profile's ID, and the base model reads `cold` while a profile runs. A base model whose profile is listed reads `hot` only when the node itself launched it.
- A profile whose ID is already the ID or an alias of an installed Splash model is skipped with an error in the log, and one whose command names a missing binary is left out. A malformed profile stops the node at start with an error.

Without profiles, the node offers and launches Splash models with the engine's one command.

## Lending a node with no engine running

`POST /v1/node/vacate` frees a node's memory for other work, such as a measurement that needs the whole machine, while the node program keeps the node:

    curl -X POST -H "Authorization: Bearer $LLM_HOME_LAB_TOKEN" -H 'Content-Type: application/json' \
      -d '{"holder": "lab-gateway", "ttl_s": 180}' http://node-a.example:8081/v1/node/vacate

- The node answers 202, drains slot-occupying requests, stops the engine's whole process group (a llama-server router included), and then reports `state: "vacant"` on `GET /v1/node/status`, with no active engine or model. Wait for `vacant` before starting the other work.
- Chat completions and the other passthrough paths answer 503 while the node is vacant.
- The holder TTL (`ttl_s`, default `policy.default_holder_ttl_s`) starts once the node is vacant. The same holder renews it by sending the same call again, which answers 200. Another holder gets 409.
- `holder` takes 1 to 256 characters on a switch, vacate or release; a longer one answers 400 and changes nothing on the node.
- `ttl_s` and `drain_timeout_s` here, and `warmup_timeout_s` on a switch, take whole seconds from 1 up to the maximum the contract sets for each: 86400 for `ttl_s`, 3600 for the two timeouts. A value outside that range answers 400 and changes nothing on the node. The node clamps the matching `policy` values in its config into the same range when it starts.
- `POST /v1/node/release` by the holder, a release with `"force": true`, or the TTL running out starts the default engine and model again. The holder of a vacant node may also switch it straight to a model.
- The holder lives in memory only. If the node program restarts while the node is vacant, it boots the default engine and model.

## Request limits

- A switch, vacate or release body larger than 16 KiB answers 413 with the contract's error body, and the node reads no more of it. Passthrough bodies, such as chat completions, may be up to 64 MiB.
- Before forwarding a lab chat, the node reads the engine's slot list to pin the chat to a free slot. It waits at most 200 ms for that list: an engine busy with a batch answers late, and the chat then goes out unpinned and is counted as foreign while it runs.
- When the engine is a llama-server router (`--models-preset` or `--models-dir` in its command), a passthrough request that does not name the active model is forwarded with `autoload=false`, in place of any `autoload` value the caller set. The router then answers it with an error instead of loading that model, so only `POST /v1/node/switch` loads models. A request that names the active model, by its ID or an alias, is forwarded as sent.

## Drains, forced releases and callers who hang up

Before a switch or vacate the node drains: it refuses new chats and waits for the lab chats it already forwarded (`lab_in_flight`). It never waits past the drain deadline, `drain_timeout_s`, at most 3600 seconds:

- At the deadline the node stops the chats still in flight and abandons the switch or vacate: it keeps or returns to the default engine and model and clears the holder.
- A release with `"force": true` does not wait at all, during a drain included: it stops the chats in flight and returns the node to the default engine and model.
- A stopped chat whose reply has not started answers 503 with `engine_unavailable`. One whose reply has started ends early, so the caller reads it as incomplete.

A caller that hangs up closes its request to the engine at once, during prompt evaluation too, instead of holding an engine slot until the first token.

`idle_read_timeout_s` in `[proxy]` ends a forwarded reply when the engine sends nothing for that many seconds after the reply's first bytes; the caller reads the reply as incomplete. It takes any positive number of seconds and defaults to 300. The wait for the first bytes, which covers prompt evaluation, has no limit.

Run the service on a node, with the token in the environment:

    LLM_HOME_LAB_TOKEN=... uv run llm-home-lab-node --config /path/to/node.toml

Checks:

    uv run pytest
    uv run ruff check .
    uv run mypy

Tests use process fakes (`tests/fakes/fake_engine.py`, `tests/fakes/fake_brew.py`) in place of llama-server, splash and brew. They never launch a real engine, splash, brew, or the production orchestrator.
