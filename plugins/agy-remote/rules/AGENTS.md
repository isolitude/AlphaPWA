# AGY Remote Rules

The `agy-remote` MCP plugin exposes remote SSH execution, task management, file operations, and SFTP file transfer bound strictly to the current Project/Workspace root.

## Tool Invocation

- In Antigravity, these tools are typically registered as **lazy-loaded** MCP tools under server `agy-remote_agy-remote` rather than top-level tool declarations.
- If `remote_*` tools do not appear directly in your top-level tool list, read their schemas in `<appDataDir>/mcp/agy-remote_agy-remote/<toolName>.json` and invoke them via `call_mcp_tool` with `ServerName: "agy-remote_agy-remote"` and `ToolName: "<toolName>"`.

## Configuration & Security

- Remote configuration is read **live on every tool call** from `<projectRoot>/.dsh/config.yml` only (no parent or subdirectory lookup).
- Only SSH key (`auth.kind: key`) or `ssh-agent` (`auth.kind: agent`) authentication is supported; password auth is disabled.
- `hostKeyFingerprint` is optional in `.dsh/config.yml`: on first connection it is recorded automatically in `<projectRoot>/.dsh/known_hosts.json`. If a **host key mismatch** error occurs later, **STOP immediately** and alert the user — never attempt to delete `.dsh/known_hosts.json` or bypass the check.

## Tool Mapping & Semantics

- `remote_run_command` / `remote_manage_task`: mirror local `run_command` and `manage_task` for the remote server.
  - Relative `workdir` resolves against `remoteRoot`.
  - When a command exceeds `wait_ms_before_async` (or `is_daemon: true`), it continues in the background and returns a `task_id` plus a `wait_command`.
- `remote_read_file`: mirrors `read_file` (`start_line`, `end_line` 1-based inclusive, `byte_offset`).
- `remote_write_file`: mirrors `write_file` (`overwrite` defaults to `false`; set `overwrite: true` or `append: true` explicitly; creates parent directories automatically).
- `remote_edit_file`: mirrors `edit_file` (`target`, `replacement`; replaces all exact occurrences).
- `remote_push` / `remote_pull`: single-file SFTP transfer between local `<projectRoot>` and remote `remoteRoot` (`overwrite` defaults to `false`). For directory transfers, archive with `tar` via `remote_run_command` first.

## Zero-Polling Long GPU Task Workflow

Do **NOT** poll long-running GPU jobs in an AI turn loop! Use the Wait Bridge instead:

1. Start the GPU command via `remote_run_command` (with `wait_ms_before_async: 5000` or `is_daemon: true`).
   - For Slurm (`sbatch`), submit the job first to get `<job_id>`, then start a lightweight watcher with `remote_run_command`:
     `while squeue -j <job_id> -h 2>/dev/null | grep -q .; do sleep 30; done; sacct -j <job_id> --format=JobID,State,ExitCode -n`
2. When `remote_run_command` returns `task_id` and `wait_command`, immediately invoke local `run_command` with that `wait_command` (`WaitMsBeforeAsync: 5000`), and **end your turn without calling more tools**.
3. `agy` will put you to sleep with zero token burn and automatically wake you up as soon as the remote GPU task finishes.
4. Use `remote_manage_task` (`status`, `kill`, `send_input`, `list`) whenever the user interrupts or asks for live progress.
