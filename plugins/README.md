# AlphaPWA Plugins

This directory hosts agent host plugins packaged alongside AlphaPWA.

## Available Plugins

### `agy-remote` (`plugins/agy-remote/`)

Project-bound remote SSH command execution, file read/write/edit, SFTP file transfer (`remote_push` / `remote_pull`), and zero-polling reactive task waiting for remote GPU clusters.

#### Prerequisites

- **Node.js 22+** (runs TypeScript entry point `mcp-server/src/index.ts` directly via Node's native type stripping, or compile via `tsc`).
- SSH key (`ssh-agent` or private key file) access to your target GPU node.

#### Installation

1. Install MCP server dependencies:

   ```bash
   cd plugins/agy-remote/mcp-server
   npm ci
   ```

   Optional sanity check:

   ```bash
   npm test
   ```

2. Mount the plugin into your Antigravity project workspace:

   ```bash
   mkdir -p .agents/plugins
   ln -s ../../plugins/agy-remote .agents/plugins/agy-remote
   ```

   *(Or copy `plugins/agy-remote` to `.agents/plugins/agy-remote` if your environment does not follow symlinks.)*

3. Configure `.dsh/config.yml` in the project root (do **not** commit credentials or host-specific `.dsh/` files to git):

   ```yaml
   remote:
     host: gpu-node-1
     port: 22
     user: phys
     remoteRoot: /path/to/remote/AlphaPWA
     timeoutMs: 60000
     auth:
       kind: key                  # or "agent"
       keyPath: ~/.ssh/id_ed25519
   ```

   On first connection, the server's host key fingerprint is recorded automatically in `.dsh/known_hosts.json`. See [`agy-remote/rules/AGENTS.md`](agy-remote/rules/AGENTS.md) for usage conventions and the zero-polling GPU wait workflow.

### `dsh-remote` (`plugins/dsh-remote/`)

The same remote capability as a DeepSeek Harness plugin bundle: `remote_exec`,
`remote_read`, `remote_write`, `remote_edit`, `remote_push`, and `remote_pull`,
backed by the `ctx.remote` SSH2 provider. Install it into a DSH profile instead
of building the Harness from source:

```bash
dsh plugin --profile web add /absolute/path/to/plugins/dsh-remote
```

It reads exactly `<session cwd>/.dsh/config.yml` — the project the session runs
in, never a parent or child directory — and records a first-seen host key in
`<session cwd>/.dsh/known_hosts.json`, so `hostKeyFingerprint` is optional.
See [`dsh-remote/README.md`](dsh-remote/README.md).
