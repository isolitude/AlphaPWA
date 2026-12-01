# cc-remote

Project-bound remote SSH tools for Claude Code. Same capability as `agy-remote` and `dsh-remote`, with tool names and parameters aligned to Claude Code's own Bash, Read, Write and Edit tools.

| Tool | Mirrors | Notes |
| --- | --- | --- |
| `remote_bash` | Bash | `command`, `description`, `timeout` (ms, default 120000, max 600000), `run_in_background`. At the timeout a foreground command moves to the background instead of being killed. No stdin. |
| `remote_read` | Read | `file_path`, `offset`, `limit`. Numbered lines, at most 2000 lines or 64 KiB per call. |
| `remote_write` | Write | `file_path`, `content`. Always overwrites, never appends. Replacing an existing file needs a prior `remote_read` that is still current. |
| `remote_edit` | Edit | `file_path`, `old_string`, `new_string`, `replace_all`. Needs a prior `remote_read`; `old_string` must match exactly once unless `replace_all`. |
| `remote_task_output` / `remote_task_stop` | TaskOutput / TaskStop | Read new output of, list, or stop background tasks. |
| `remote_push` / `remote_pull` | none | One file over SFTP, atomic, refuses to overwrite unless `overwrite: true`. |

Claude Code names these `mcp__plugin_cc-remote_remote__<tool>`. All tools are marked `anthropic/alwaysLoad`, and the server entry sets `alwaysLoad`, so they are present from the first turn instead of behind tool search.

## Install

```bash
cd plugins/cc-remote
npm ci            # a plugin loaded in place gets no automatic dependency install
claude --plugin-dir /absolute/path/to/plugins/cc-remote
```

Requires Node 22.6+ (Node 24 recommended) because the server runs its TypeScript source through type stripping. Claude Code copies marketplace-installed plugins into its cache and runs `npm ci` there on its own (the lockfile is in the plugin root for that reason).

## Project configuration

The server is started with `--project-dir ${CLAUDE_PROJECT_DIR}` and reads exactly `<project>/.dsh/config.yml` on every call. Format and host-key handling are the same as `agy-remote`:

```yaml
remote:
  host: gpu-node-1
  port: 22
  user: phys
  remoteRoot: /path/to/remote/project
  auth:
    kind: key            # or "agent"
    keyPath: ~/.ssh/id_ed25519
```

Password authentication is not supported. The first connection records the host key in `.dsh/known_hosts.json`; a changed key is a hard error that the agent must report to you. Keep `.dsh/` out of version control.

## Waiting for long jobs

When a command goes to the background, `remote_bash` returns a `task_id` and a `wait_command`. The agent runs `wait_command` with Bash `run_in_background: true` and ends its turn. The command blocks on a local UNIX socket owned by the MCP server and exits when the remote task finishes. See `skills/remote/SKILL.md`.

Background tasks live in the MCP server process and are lost when Claude Code exits.

## Differences from agy-remote

- No PreToolUse hook and no pending-context files: Claude Code starts one server per project and passes the project root directly.
- No `workdir`, `append`, `byte_offset` or `send_input`; use `cd` inside the command, read-then-write, `offset`/`limit`, and no interactive stdin.
- `remote_edit` rejects an ambiguous `old_string`; `agy-remote` replaced every occurrence.
- Read-before-write protection is kept in server memory for the session.

## Develop

```bash
npm run typecheck
npm test            # in-process mock SSH server, no network
claude plugin validate .
```
