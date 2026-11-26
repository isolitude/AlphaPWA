/**
 * Resolve the remote configuration that backs the `remote_*` tools from exactly
 * one file, `<session cwd>/.dsh/config.yml`: no parent directory is searched and
 * no child directory is scanned, so a tool call always acts on the project it is
 * running in. The `remote:` block becomes a fully-materialized
 * {@link RemoteConnection}. Credentials resolve here (`keyPath` files are read,
 * `passwordRef` names resolve through `ctx.credentials`) but never enter a tool
 * argument or result surface. An optional `proxyJump:` block becomes the
 * connection's jump hop with its own auth and configured fingerprint.
 *
 * The host-key fingerprint is optional: a pinned value is enforced as given, and
 * an absent one defers to `<session cwd>/.dsh/known_hosts.json`, where the first
 * key seen is recorded and every later key must match.
 * @module dsh-remote/tools/config
 */

import { readFile } from 'node:fs/promises'
import { isAbsolute, join } from 'node:path'
import type { Context } from '@deepseek-ai/cordis'
import { credentialRef } from '@deepseek-ai/dsh-credentials'
import type { Session } from '@deepseek-ai/dsh-session'
import { RemoteError } from '../executor.ts'
import type { RemoteAuth, RemoteConnection, RemoteJumpHost } from '../executor.ts'
import { parse as parseYaml } from 'yaml'
/** `remote:` block declared in a project `.dsh/config.yml`. */
export interface RemoteConfigFile {
  host: unknown
  port?: unknown
  user: unknown
  remoteRoot: unknown
  /** Auth block: `{ kind: 'key', keyPath?, passphraseRef? } | { kind: 'password', passwordRef } | { kind: 'agent' }`. */
  auth?: unknown
  /** Configured host-key SHA256 fingerprint. Absent = trust the first key seen and record it. */
  hostKeyFingerprint?: unknown
  /** Optional SSH jump (bastion) host block reached before the target. */
  proxyJump?: unknown
  /** Positive command deadline. Default 60s. */
  timeoutMs?: unknown
  /** Connection-establishment deadline. Default 15s. */
  connectTimeoutMs?: unknown
  /** Positive transfer cap in bytes. Default 256 MiB. */
  maxTransferBytes?: unknown
  /** Empty when the file or the `remote:` block is absent. */
  missing?: boolean
}

/** The project directory that owns the remote configuration: one session cwd, resolved absolutely.
 * @param cwd - the calling session's working directory (absolute, or relative to the process cwd).
 * @returns the absolute project directory.
 */
export function projectDirOf(cwd: string): string {
  return isAbsolute(cwd) ? cwd : join(process.cwd(), cwd)
}

/** The one configuration file this plugin reads, `<dir>/.dsh/config.yml`.
 * @param dir - the absolute project directory.
 * @returns the absolute configuration path (whether or not it exists, and never a parent's).
 */
export function configPathOf(dir: string): string {
  return join(dir, '.dsh', 'config.yml')
}

/** The one host-key store this plugin reads and writes, `<dir>/.dsh/known_hosts.json`.
 * @param dir - the absolute project directory.
 * @returns the absolute known-hosts path.
 */
export function knownHostsPathOf(dir: string): string {
  return join(dir, '.dsh', 'known_hosts.json')
}

/** One awkward helper: assert a schema value exists in a config block. */
function required(field: string, value: unknown): string {
  if (typeof value !== 'string' || value.length === 0) {
    throw new RemoteError(`remote config: '${field}' must be a non-empty string`, 'REMOTE_CONNECT_FAILED')
  }
  return value
}

function positiveInteger(field: string, value: unknown, fallback: number): number {
  if (value === undefined) return fallback
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
    throw new RemoteError(`remote config: '${field}' must be a positive number`, 'REMOTE_CONNECT_FAILED')
  }
  return value
}

/** Resolve one credential reference; the credentials service is optional unless used. */
async function resolveCredential(
  ctx: Context,
  ref: string,
): Promise<{ value: string } | undefined> {
  const credentials = ctx.get('credentials')
  if (credentials === undefined) {
    throw new RemoteError(
      `remote config: credential '${ref}' requested but no credentials service is mounted; load @deepseek-ai/dsh-credentials-local`,
      'REMOTE_AUTH_FAILED',
    )
  }
  return credentials.resolve(credentialRef(ref))
}

/**
 * Resolve the auth materialization for one config file auth block.
 * @param ctx - the plugin context, used for credential references.
 * @param projectDir - the project directory relative key paths resolve against.
 * @param auth - the `remote.auth:` (or `remote.proxyJump.auth:`) block.
 * @returns the materialized authentication for this hop.
 * @throws {RemoteError} `REMOTE_AUTH_FAILED` for an unknown kind or an unresolved reference.
 */
async function resolveAuth(
  ctx: Context,
  projectDir: string,
  auth: unknown,
): Promise<RemoteAuth> {
  if (auth === undefined || typeof auth !== 'object' || auth === null) {
    // Default: key file at the project .dsh/secrets/id_ed25519.
    return { kind: 'key', keyPath: join(projectDir, '.dsh', 'secrets', 'id_ed25519') }
  }
  const block = auth as Record<string, unknown>
  const kind = block['kind']
  if (kind === 'key') {
    const keyPath = block['keyPath']
    if (typeof keyPath !== 'string' || keyPath.length === 0) {
      throw new RemoteError("remote config: auth.kind 'key' requires a keyPath", 'REMOTE_AUTH_FAILED')
    }
    const absolute = isAbsolute(keyPath) ? keyPath : join(projectDir, keyPath)
    const passphraseRef = block['passphraseRef']
    if (passphraseRef !== undefined) {
      if (typeof passphraseRef !== 'string') {
        throw new RemoteError('remote config: passphraseRef must be a string', 'REMOTE_AUTH_FAILED')
      }
      const hit = await resolveCredential(ctx, passphraseRef)
      if (hit === undefined) {
        throw new RemoteError(
          `remote config: passphrase credential '${passphraseRef}' is not configured`,
          'REMOTE_AUTH_FAILED',
        )
      }
      return { kind: 'key', keyPath: absolute, passphrase: hit.value }
    }
    return { kind: 'key', keyPath: absolute }
  }
  if (kind === 'password') {
    const passwordRef = block['passwordRef']
    if (typeof passwordRef !== 'string' || passwordRef.length === 0) {
      throw new RemoteError("remote config: auth.kind 'password' requires a passwordRef", 'REMOTE_AUTH_FAILED')
    }
    const hit = await resolveCredential(ctx, passwordRef)
    if (hit === undefined) {
      throw new RemoteError(
        `remote config: password credential '${passwordRef}' is not configured`,
        'REMOTE_AUTH_FAILED',
      )
    }
    return { kind: 'password', password: hit.value }
  }
  if (kind === 'agent') {
    return { kind: 'agent' }
  }
  throw new RemoteError(
    `remote config: unknown auth.kind '${String(kind)}' (expected key | password | agent)`,
    'REMOTE_AUTH_FAILED',
  )
}

/**
 * Resolve an optional `remote.proxyJump:` block into a {@link RemoteJumpHost}.
 * @param ctx - the plugin context, used for the hop's credential references.
 * @param projectDir - the project directory relative key paths resolve against.
 * @param proxyJump - the `remote.proxyJump:` block, when present.
 * @returns the jump hop, or undefined when the block is absent.
 * @throws {RemoteError} when the block is malformed.
 */
async function resolveProxyJump(
  ctx: Context,
  projectDir: string,
  proxyJump: unknown,
): Promise<RemoteJumpHost | undefined> {
  if (proxyJump === undefined) return undefined
  if (typeof proxyJump !== 'object' || proxyJump === null) {
    throw new RemoteError('remote config: proxyJump must be a block with host and user', 'REMOTE_CONNECT_FAILED')
  }
  const block = proxyJump as Record<string, unknown>
  const host = required('remote.proxyJump.host', block['host'])
  const user = required('remote.proxyJump.user', block['user'])
  const auth = await resolveAuth(ctx, projectDir, block['auth'])
  return {
    host,
    port: positiveInteger('remote.proxyJump.port', block['port'], 22),
    user,
    auth,
    ...(typeof block['hostKeyFingerprint'] === 'string' && block['hostKeyFingerprint'].length > 0
      ? { hostKeyFingerprint: block['hostKeyFingerprint'] }
      : {}),
  }
}

/**
 * Load and materialize the remote connection for the calling session from exactly
 * `<session cwd>/.dsh/config.yml`.
 * @param ctx - the plugin context (used for credential resolution).
 * @param session - the calling agent's session, whose cwd names the one project directory consulted.
 * @returns the resolved connection, or undefined when that file is absent or declares no `remote:` block.
 * @throws {RemoteError} when the file cannot be read, parsed, or materialized.
 */
export async function loadRemoteConnection(
  ctx: Context,
  session: Session,
): Promise<RemoteConnection | undefined> {
  const cwd = session.header.cwd
  if (cwd === undefined) return undefined
  const projectDir = projectDirOf(cwd)
  const configPath = configPathOf(projectDir)
  let text: string
  try {
    text = await readFile(configPath, 'utf8')
  } catch (cause) {
    // An absent file means "this project has no remote configuration"; anything
    // else (permissions, a directory in its place) is a real failure to report.
    if ((cause as NodeJS.ErrnoException).code === 'ENOENT') return undefined
    throw new RemoteError(
      `cannot read '${configPath}': ${cause instanceof Error ? cause.message : String(cause)}`,
      'REMOTE_CONNECT_FAILED',
      { cause },
    )
  }
  let raw: unknown
  try {
    raw = parseYaml(text)
  } catch (cause) {
    /* v8 ignore next 2 -- the YAML parser rejects with Error instances; a bare-value cause is defensive. */
    throw new RemoteError(
      `cannot parse '${configPath}': ${cause instanceof Error ? cause.message : String(cause)}`,
      'REMOTE_CONNECT_FAILED',
      { cause },
    )
  }
  if (typeof raw !== 'object' || raw === null) return undefined
  const root = raw as Record<string, unknown>
  const remote = root['remote']
  if (typeof remote !== 'object' || remote === null) return undefined
  const cfg = remote as RemoteConfigFile
  const host = required('remote.host', cfg.host)
  const user = required('remote.user', cfg.user)
  const remoteRoot = required('remote.remoteRoot', cfg.remoteRoot)
  const auth = await resolveAuth(ctx, projectDir, cfg.auth)
  const proxyJump = await resolveProxyJump(ctx, projectDir, cfg.proxyJump)
  // The optional command deadline rides the connection so a per-project
  // config overrides the plugin-wide default resolved in the tool layer.
  const timeoutMs = positiveInteger('remote.timeoutMs', cfg.timeoutMs, Number.NaN)
  return {
    id: projectDir,
    host,
    port: positiveInteger('remote.port', cfg.port, 22),
    user,
    auth,
    remoteRoot,
    connectTimeoutMs: positiveInteger('remote.connectTimeoutMs', cfg.connectTimeoutMs, 15_000),
    ...(Number.isNaN(timeoutMs) ? {} : { timeoutMs }),
    maxTransferBytes: positiveInteger('remote.maxTransferBytes', cfg.maxTransferBytes, 256 * 1024 * 1024),
    knownHostsPath: knownHostsPathOf(projectDir),
    ...(typeof cfg.hostKeyFingerprint === 'string' && cfg.hostKeyFingerprint.length > 0
      ? { hostKeyFingerprint: cfg.hostKeyFingerprint }
      : {}),
    ...(proxyJump !== undefined ? { proxyJump } : {}),
  }
}
