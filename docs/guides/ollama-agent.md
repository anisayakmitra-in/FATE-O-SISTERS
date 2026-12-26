> **Historical Note:** This guide documents the archived Python prototype removed during the 100% Pure Rust migration. For the current Rust/Candle stack, see [`README.md`](../../README.md) and [`HANDOFF.md`](../../HANDOFF.md).

# Running MOIRA with Ollama

This path runs MOIRA's native agent loop against weights served by a local
Ollama process. It does not invoke another agent or require an external harness.

## Current prerequisites

- Python 3.11 or newer;
- the `research/` package and its dependencies;
- Ollama listening on `http://127.0.0.1:11434`; and
- a pulled MOIRA model artifact that supports the structured action schema.

The repository does not yet contain or publish trained MOIRA weights. Until an
artifact is published, the command can be tested against the mocked Ollama API
used by the test suite but cannot run genuine MOIRA inference.

## Run

From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = (Resolve-Path "research/src").Path
$moiraModel = "<published-moira-ollama-tag>"
python -m moira agent run-ollama `
  --model $moiraModel `
  --task "Find the files that define MOIRA's parameter ledger and explain them." `
  --workspace (Resolve-Path ".") `
  --mode lachesis `
  --role planner `
  --max-steps 8 `
  --max-effects 4
```

An installed wheel also exposes the equivalent `moira` command through the
package's console entry point.

MOIRA's speech is written to standard error so standard output remains a final
machine-readable JSON result. Questions and exact-request approval prompts are
interactive.

## Read-only boundary

The current standalone policy registers two tools:

| Tool | Target | Limit |
|---|---|---|
| `workspace.read` | Relative regular-file path | 1 MiB per file |
| `workspace.search` | Literal UTF-8 text query | 2,000 files, 16 MiB, 200 matches |

The selected workspace is resolved before the run. Absolute paths, `..`
traversal, links and Windows reparse points are rejected. Search does not follow
linked directories. This default profile does not expose write, delete, process,
shell, browser, credential, network, package-management, or model-promotion
tools.

## Developer profile

Writes and processes are opt-in capabilities. Register them only for a task
that needs them:

```powershell
python -m moira agent run-ollama `
  --model $moiraModel `
  --task "Make the approved source change and run the focused tests." `
  --workspace (Resolve-Path ".") `
  --allow-write `
  --allow-command git `
  --allow-command python `
  --command-timeout 30
```

`workspace.write` treats `payload_text` as the complete replacement content for
one file. It has a 1 MiB limit, writes a temporary sibling, flushes it, and uses
an atomic replace. It may create a file when its parent already exists. It
rejects escaping paths, links, directories, missing parents, and `.git`.

`process.run` accepts no payload. Its target must be JSON with exactly these
fields:

```json
{"command":"git","args":["status","--short"]}
```

The executable must have been supplied through `--allow-command` before the
run. MOIRA cannot add commands to that allowlist. Execution uses argv directly,
never a command shell. The working directory is the selected workspace; stdin
is closed; the environment is filtered; output defaults to 1 MiB; and timeout
defaults to 30 seconds.

Allowlisting an interpreter such as Python grants that interpreter's inherent
capabilities after each exact command is approved. Do that only when the task
requires it and inspect the displayed argv carefully.

Before either sensitive effect runs, the terminal displays its capability,
target, payload byte count, payload digest, and full request digest. The
operator must type `yes`. Declining leaves the effect unexecuted and returns an
approval-required status.

Each model action consumes one turn. Each tool request consumes one effect,
including requests denied by policy. The default step budget is eight. The
default effect budget is the smaller of four and the step budget. A requested
effect budget cannot exceed the step budget.

## Ollama boundary

The adapter sends a non-streaming request to `/api/chat` with temperature zero
and a strict JSON schema. The model must return exactly one of `speak`,
`ask_user`, `use_tool`, or `finish`. Tool results are labeled untrusted data in
the next action context.

Only loopback Ollama URLs are accepted. Remote inference needs a separate
authenticated transport design; it is not enabled by this command.
