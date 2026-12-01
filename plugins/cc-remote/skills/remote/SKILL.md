---
name: remote
description: Run, wait for and recover long remote jobs (GPU training, Slurm sbatch, data transfers) on the project SSH server with the cc-remote tools, without polling. Use when a task needs the remote machine for more than a couple of minutes.
---

# Long remote jobs without polling

The `remote_*` tools act on the server named in `<project>/.dsh/config.yml`. Local files use the built-in tools; remote files use `remote_read`, `remote_write` and `remote_edit`.

## Start the job

1. Run the command with `remote_bash` and `run_in_background: true`. A foreground command that outlives its `timeout` moves to the background on its own, so a plain call is also safe.
2. For Slurm, submit first and capture the job id, then start a watcher as a second background command:

   ```bash
   while squeue -j <job_id> -h 2>/dev/null | grep -q .; do sleep 30; done
   sacct -j <job_id> --format=JobID,State,ExitCode -n
   ```

3. The result contains `task_id` and `wait_command`.

## Wait

Run `wait_command` exactly as returned with the built-in `Bash` tool and `run_in_background: true`, then end the turn without calling more tools. The command blocks silently on a local socket and exits when the remote task finishes, which wakes you with the remote exit code and output tail.

Do not loop on `remote_task_output` to watch progress. Use it when the user asks for status, or after the wait returns and you need the full output. `remote_task_stop` terminates a task.

## Limits to know

- Tasks live in the MCP server process. If Claude Code restarts, the server and its task list are gone and `wait_command` fails with "task not found". The remote process may still be running; inspect it with `remote_bash` (`ps`, `squeue`, log files). Launch jobs that must survive a restart with `nohup`/`sbatch` and write logs to a file under `remoteRoot`.
- `remote_bash` has no stdin. A command that waits for input sees end of file.
- Output returned inline is capped at about 30,000 characters per stream. For larger logs, redirect to a file and read it in pages with `remote_read`.
- Moving data: `remote_push` and `remote_pull` transfer one file each. For directories, create a tar archive with `remote_bash`, then transfer the archive.

## Host key changes

A `REMOTE_HOST_KEY_MISMATCH` error means the server presented a different key than the one recorded in `.dsh/known_hosts.json`. Stop and ask the user. Do not delete or edit that file, and do not put the new fingerprint into the config yourself.
