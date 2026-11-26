# dsh-remote rules

The `remote_*` tools act on the server named by `<session cwd>/.dsh/config.yml`.

## Configuration

- That one file is the entire configuration: no parent directory and no child
  directory is read. If a project needs a different server, it needs its own
  `.dsh/config.yml`.
- `hostKeyFingerprint` is optional. The first connection records the server key
  in `<session cwd>/.dsh/known_hosts.json`.
- `auth.kind` is `key` (a private key file), `agent` (the forwarded ssh-agent),
  or `password` (a `passwordRef` naming a stored credential).

## When a host key changed

A `REMOTE_HOST_KEY_MISMATCH` that reports a **changed** key means the server
presented a key other than the recorded one. **Stop and ask the user.** Never
delete, edit, or bypass `.dsh/known_hosts.json`, and never set
`hostKeyFingerprint` to the newly presented value on your own initiative: that
value is exactly what an interception would present.

A first-seen key is recorded silently and is not an error.

## Tools

- `remote_exec` — a `bash` command in `remoteRoot` (or `workdir`). Pass
  `run_in_background: true` for long runs; collect with `job_output`, stop with
  `job_kill`.
- `remote_read` / `remote_write` / `remote_edit` — text files, paged and atomic.
- `remote_push` / `remote_pull` — one file each way over SFTP, against the local
  session workspace.

Paths given to these tools are relative to the configured remote root unless
absolute. Overwriting an existing file requires `overwrite: true`.
