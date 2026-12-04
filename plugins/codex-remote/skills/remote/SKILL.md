---
name: remote
description: Run commands, edit files, transfer data, and wait for jobs on the project's SSH server using codex-remote. Use when the task needs the remote environment configured in .dsh/config.yml.
---

# Project SSH tools

The MCP server reads exactly its bound project's `.dsh/config.yml` on each connection call. `remoteRoot` is the default remote working directory. Local commands and local files use native Codex tools; remote operations use the plugin tools.

| Native tool | Remote tool | Contract |
| --- | --- | --- |
| `exec_command` | `remote_exec_command` | `cmd`, `workdir`, `shell`, `login`, `tty`, `yield_time_ms`, `max_output_tokens` |
| `write_stdin` | `remote_write_stdin` | `session_id`, `chars`, `yield_time_ms`, `max_output_tokens` |
| `apply_patch` | `remote_apply_patch` | Same patch syntax, passed in the MCP `patch` string field |

Read and search remotely through `remote_exec_command`, for example `rg --files`, `rg -n pattern path`, or `sed -n '1,160p' file`. Use `remote_apply_patch` to add, update, move, or delete remote text files. Patch paths and SFTP remote paths resolve against `remoteRoot`, not the last command's `workdir`. A command's working directory does not carry over to the next call.

Remote commands use `/bin/bash` with `login: true` by default. Set `tty: true` when interactive stdin or Ctrl-C will be needed. Without a TTY, stdin closes immediately. `yield_time_ms` controls when the call returns, never when the remote command is killed. A running command returns a numeric `session_id`; use **remote** `write_stdin` for it. Native and remote session IDs are separate even if their numbers happen to match. Empty `chars` waits and returns incremental output; `chars: "\u0003"` sends Ctrl-C to a TTY session.

## Long jobs

For a quiet job that will take minutes, use the returned `wait_command` to wait for its completion event:

1. Start it with `remote_exec_command`. Save its remote `session_id` and `wait_command`.
2. Run `wait_command` exactly as returned with **local** `exec_command`. It blocks on a local UNIX socket without repeatedly querying SSH.
3. If the local command yields a session, wait on that **local** session using native `write_stdin`, choosing a longer supported wait interval. Keep the turn active until completion; ending a turn does not guarantee an automatic wakeup.
4. The bridge returns JSON containing the remote `exit_code` or a bridge error. Its own process exit code describes the bridge, not the remote job. Collect the remote output once with `remote_write_stdin` and the saved **remote** session ID.

For Slurm, submit with `sbatch`, capture the job ID, and start a remote watcher as another command, for example:

```sh
while squeue -j <job_id> -h 2>/dev/null | grep -q .; do sleep 30; done
sacct -j <job_id> --format=JobID,State,ExitCode -n
```

Use the watcher's `wait_command`. Read Slurm's final state and exit code; a successful watcher alone doesn't establish that the job succeeded.

Sessions and wait sockets belong to the MCP process. After a restart, inspect the remote process, scheduler, and logs before resubmitting. Use `sbatch` or `nohup` with log files for jobs that must survive disconnection. Large output is bounded and can be truncated; redirect substantial logs to a remote file and read selected ranges.

## Transfers

`remote_push(local_path, remote_path, overwrite?)` and `remote_pull(remote_path, local_path, overwrite?)` transfer a single file. Local paths resolve against the bound local project. Existing targets require explicit `overwrite: true`. For directories, create an archive remotely or locally and transfer the archive.

## Host key changes

`REMOTE_HOST_KEY_MISMATCH` means the SSH server key differs from the pinned key. Report the mismatch and ask whether the key was intentionally rotated. Do not delete or edit `.dsh/known_hosts.json`, or replace the configured fingerprint to bypass verification.
