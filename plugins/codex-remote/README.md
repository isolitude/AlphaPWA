# codex-remote

Project-bound SSH tools for Codex, maintained independently of the other remote plugins. Uses the same `<project>/.dsh/config.yml` format as `cc-remote` and `agy-remote`.

| Tool | Codex counterpart | Interface |
| --- | --- | --- |
| `remote_exec_command` | `exec_command` | `cmd`, `workdir`, `shell`, `login`, `tty`, `yield_time_ms`, `max_output_tokens` |
| `remote_write_stdin` | `write_stdin` | `session_id`, `chars`, `yield_time_ms`, `max_output_tokens` |
| `remote_apply_patch` | `apply_patch` | Codex patch syntax in `{ "patch": "*** Begin Patch\n...\n*** End Patch" }` |
| `remote_push` / `remote_pull` | SFTP transfer | `local_path`, `remote_path`, `overwrite` |

Read/search with remote commands (`rg`, `sed`, `cat`), as Codex does locally. Native sandbox/approval override fields aren't exposed: this MCP server runs SSH actions under its own configured identity; local shell sandbox settings do not confine remote commands. Commands may access anything that SSH account can access. Patch and transfer paths are lexically checked against `remoteRoot`, and local transfer paths against the project root; these checks are not a remote filesystem sandbox.

## Requirements and dependencies

Requires Node.js 22.18+ (Node 24 recommended) for native TypeScript stripping, a remote POSIX environment with Bash, `base64`, and `ps`, and SSH key or agent authentication. Patches run in the local server over SFTP; no remote Python, Git, or `apply_patch` executable is needed.

```sh
cd /absolute/path/to/AlphaPWA/plugins/codex-remote
npm ci
```

Dependencies belong to this plugin, including when copying it to another installation. Local plugin loading doesn't replace `npm ci`. When distributing a preinstalled bundle, include its runtime dependencies.

## Install as a Codex plugin

The catalog at `plugins/.agents/plugins/marketplace.json` is rooted at `plugins/`. Add that directory as a local marketplace:

```sh
codex plugin marketplace add /absolute/path/to/AlphaPWA/plugins
codex plugin add codex-remote@alphapwa
```

Start a new Codex session in the project containing `.dsh/config.yml`. In the desktop app, refresh/restart if necessary, then select the AlphaPWA marketplace in the plugin browser. The bundle includes the `remote` skill and starts a stdio MCP server through `mcp.json`.

The server binds to its startup working directory. `--project-dir /absolute/project/path` overrides it, followed by `CODEX_REMOTE_PROJECT_DIR` when the option is absent. It never searches parent or child directories, and client roots notifications cannot redirect the bound project. When a host launches MCP servers from another directory, use the explicit MCP configuration below. A fixed project binding is appropriate for one project; configure a distinct server for another project.

## Direct MCP configuration

For deterministic project binding, add this to the project's `.codex/config.toml` (trusted project) or your Codex user configuration:

```toml
[mcp_servers.remote]
command = "node"
args = [
  "/absolute/path/to/AlphaPWA/plugins/codex-remote/mcp-server/src/index.ts",
  "--project-dir",
  "/absolute/path/to/project"
]
tool_timeout_sec = 360
```

Use either the plugin's MCP server or the direct configuration to avoid duplicate tool sets. Direct MCP configuration doesn't install the skill: copy `skills/remote` into the project's `.agents/skills/remote`, or your personal skills directory, if using this route.

## Project configuration

```yaml
remote:
  host: gpu-node-1
  port: 22
  user: phys
  remoteRoot: /data/phys/project
  auth:
    kind: key                 # or agent
    keyPath: .dsh/secrets/id_ed25519
```

Key paths resolve against the bound local project; use an absolute path for keys elsewhere (`~` isn't expanded). Without `auth`, the default key is `.dsh/secrets/id_ed25519`. ProxyJump and optional explicit host-key fingerprints use the same configuration as the other MCP remote plugins. First connection records the host key in `.dsh/known_hosts.json`; changed keys fail. Keep `.dsh/` out of version control.

## Command sessions and waiting

Results include `output`, `wall_time_seconds`, and either `exit_code` or a numeric `session_id`. A running command also returns `wait_command`. Output after each call is incremental; token budgets are approximate, and each stream retains at most 256 KiB. `exec_command` defaults to a 10-second yield (maximum 30 seconds). `write_stdin` defaults to 250 ms with input or 5 seconds without (maximum 300 seconds; stay below the configured MCP timeout). Neither budget kills the remote process.

Set `tty: true` to keep stdin open; send `chars: "\u0003"` to interrupt through the terminal. Without TTY, commands see EOF. PTY output may include terminal escapes, echo and merged stderr, just like a terminal. Shell defaults to `/bin/bash`, with `login: true`. Working directory defaults to `remoteRoot` and is independent per command.

For long jobs, run the returned `wait_command` with local `exec_command`, wait on the local session using native `write_stdin`, then collect remote output with `remote_write_stdin`. The bridge waits on a local socket without polling the remote job. It reports the remote exit code in JSON; its own exit code describes bridge success. This doesn't guarantee automatic wakeup after ending a Codex turn. See `skills/remote/SKILL.md` for the workflow and Slurm example.

Session IDs and sockets are lost when the MCP server exits. Jobs that must survive disconnects should use `sbatch` or `nohup` and persistent logs; inspect those before restarting work.

## Patches and transfers

`remote_apply_patch` accepts Add File, Delete File, Update File, Move to, `@@` context and End of File markers. All contexts and paths are checked before writes begin. Each file is published separately by SFTP rename; a transport failure during a multi-file patch can leave earlier files applied. Existing executable permission bits are preserved. Text files and patch payloads are limited to 16 MiB.

`remote_push` and `remote_pull` transfer one file up to `remote.maxTransferBytes` (default 256 MiB). Existing destinations require `overwrite: true`. Transfer directories as archives.

## Develop

```sh
npm run typecheck
npm test
```

Tests use an in-process SSH2/SFTP server bound to loopback, with temporary files and keys. They cover command sessions, mock PTY input/interrupts, completion bridging, patches, transfers, project binding, and host-key verification. They don't connect to a real GPU server.

Packaging follows [OpenAI's plugin guide](https://developers.openai.com/plugins/build/plugins) and [local MCP packaging](https://developers.openai.com/plugins/deploy/desktop-only).
