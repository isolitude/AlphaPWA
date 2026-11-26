# dsh-remote

Remote SSH execution for DeepSeek Harness, bound to the project the session is
running in.

The bundle mounts two things: `ctx.remote` (an SSH2 provider with pooled
connections and atomic SFTP transfers) and six model-facing tools that use it —
`remote_exec`, `remote_read`, `remote_write`, `remote_edit`, `remote_push`,
`remote_pull`.

## Configuration is one file

Read exactly `<session cwd>/.dsh/config.yml`. No parent directory is searched and
no child directory is scanned, so a session working in `analyses/kk_dis` never
picks up the repository-level configuration by accident.

```yaml
remote:
  host: gpu-node-1
  port: 22
  user: phys
  remoteRoot: /data/phys/project
  auth:
    kind: key                  # or "agent"
    keyPath: ~/.ssh/id_ed25519
  # hostKeyFingerprint is optional; see below.
```

Relative `keyPath` values resolve against the directory holding `.dsh/`, so
`.dsh/secrets/id_ed25519` is the default when the `auth:` block is omitted.
`auth.kind: password` takes a `passwordRef` naming a credential in the
`credentials` service rather than a plaintext password.

## Host keys are captured on first use

Pinning the server's host key by hand is not required. On the first successful
connection the provider records the key in `<session cwd>/.dsh/known_hosts.json`
and accepts it; every later connection must present the same key.

- A **changed** key is a hard failure. The error names the recorded fingerprint,
  when it was recorded, and the file that holds it. Never delete that file to get
  past the error — ask the user whether the server key was rotated deliberately.
- A configured `hostKeyFingerprint` (in `.dsh/config.yml`, and separately under
  `proxyJump:`) overrides the store entirely: it is checked, never recorded, and
  a mismatch fails.
- Both values accept the form `ssh-keygen -lf` prints, with or without the
  `SHA256:` prefix.

Keep `.dsh/known_hosts.json` out of version control along with the rest of
`.dsh/`.

## Install

```sh
dsh plugin --profile web add /absolute/path/to/plugins/dsh-remote
```

The profile then lists the bundle and applies its patch. Restart the profile to
load it.

The package ships its TypeScript source and loads it through Node's type
stripping, so a checkout needs no build step. It does need its own dependencies
installed — `npm install` in this directory — because the Harness resolves a
linked plugin's imports of `ssh2` and `yaml` from the plugin, not from the
installation. DSH packages themselves resolve from the installation.

## Layout

| Path | Role |
| --- | --- |
| `src/index.ts` | Package entry: composes the provider and tools, re-exports the seam |
| `src/executor.ts` | `ctx.remote` service definition and vocabulary |
| `src/types.ts` | Connection, request, result, and error types |
| `src/provider.ts` | SSH2 provider: pooling, runs, SFTP, ProxyJump |
| `src/known-hosts.ts` | Host-key pinning and trust-on-first-use store |
| `src/tools/` | The six `remote_*` tool registrations and the config loader |
| `tests/` | `node --test` coverage of config resolution, host-key trust, and tool wiring |
| `cordis.patch.yml` | Bundle patch inserting the provider and tool rows |
