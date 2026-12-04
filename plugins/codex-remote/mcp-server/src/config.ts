/**
 * Per-call real-time loader for `<projectRoot>/.dsh/config.yml`.
 * Strictly bound to `projectRoot` — never walks up or down the filesystem.
 * Supports key and agent authentication only (password auth is disallowed).
 */

import { readFile } from 'node:fs/promises'
import { isAbsolute, join } from 'node:path'
import { parse as parseYaml } from 'yaml'
import { RemoteError, messageOf } from './errors.ts'
import { knownHostsPathForProject } from './known-hosts.ts'

export type RemoteAuth =
  | { kind: 'key'; keyPath: string }
  | { kind: 'agent' }

export interface RemoteJumpHost {
  host: string
  port: number
  user: string
  auth: RemoteAuth
  hostKeyFingerprint?: string
}

export interface RemoteConnection {
  projectRoot: string
  configPath: string
  knownHostsPath: string
  host: string
  port: number
  user: string
  auth: RemoteAuth
  remoteRoot: string
  connectTimeoutMs: number
  timeoutMs?: number
  maxTransferBytes: number
  hostKeyFingerprint?: string
  proxyJump?: RemoteJumpHost
}

export const DEFAULT_CONNECT_TIMEOUT_MS = 15_000
export const DEFAULT_MAX_TRANSFER_BYTES = 256 * 1024 * 1024

function requireNonEmptyString(field: string, value: unknown): string {
  if (typeof value !== 'string' || value.trim().length === 0) {
    throw new RemoteError(`remote config: '${field}' must be a non-empty string`, 'REMOTE_CONFIG_INVALID')
  }
  return value
}

function optionalPositiveInt(field: string, value: unknown, fallback: number): number {
  if (value === undefined) return fallback
  if (typeof value !== 'number' || !Number.isFinite(value) || !Number.isInteger(value) || value <= 0) {
    throw new RemoteError(`remote config: '${field}' must be a positive integer`, 'REMOTE_CONFIG_INVALID')
  }
  return value
}

function optionalFingerprint(field: string, value: unknown): string | undefined {
  if (value === undefined || value === null || value === '') return undefined
  if (typeof value !== 'string') {
    throw new RemoteError(`remote config: '${field}' must be a string when set`, 'REMOTE_CONFIG_INVALID')
  }
  return value.trim()
}

function resolveAuth(projectRoot: string, fieldPrefix: string, rawAuth: unknown): RemoteAuth {
  if (rawAuth === undefined) {
    return { kind: 'key', keyPath: join(projectRoot, '.dsh', 'secrets', 'id_ed25519') }
  }
  if (typeof rawAuth !== 'object' || rawAuth === null) {
    throw new RemoteError(`remote config: '${fieldPrefix}' must be an object`, 'REMOTE_CONFIG_INVALID')
  }
  const block = rawAuth as Record<string, unknown>
  const kind = block['kind']
  if (kind === 'password' || block['passwordRef'] !== undefined || block['passphraseRef'] !== undefined) {
    throw new RemoteError(
      `remote config: '${fieldPrefix}' uses password/passphrase auth, which is disabled in codex-remote; use SSH key (kind: key) or ssh-agent (kind: agent)`,
      'REMOTE_AUTH_UNSUPPORTED',
    )
  }
  if (kind === 'key') {
    const rawKeyPath = requireNonEmptyString(`${fieldPrefix}.keyPath`, block['keyPath'])
    const keyPath = isAbsolute(rawKeyPath) ? rawKeyPath : join(projectRoot, rawKeyPath)
    return { kind: 'key', keyPath }
  }
  if (kind === 'agent') {
    return { kind: 'agent' }
  }
  throw new RemoteError(
    `remote config: unknown '${fieldPrefix}.kind' (${String(kind)}); expected 'key' or 'agent'`,
    'REMOTE_CONFIG_INVALID',
  )
}

function resolveProxyJump(projectRoot: string, rawJump: unknown): RemoteJumpHost | undefined {
  if (rawJump === undefined) return undefined
  if (typeof rawJump !== 'object' || rawJump === null) {
    throw new RemoteError('remote config: proxyJump must be an object with host and user', 'REMOTE_CONFIG_INVALID')
  }
  const block = rawJump as Record<string, unknown>
  const host = requireNonEmptyString('remote.proxyJump.host', block['host'])
  const user = requireNonEmptyString('remote.proxyJump.user', block['user'])
  const port = optionalPositiveInt('remote.proxyJump.port', block['port'], 22)
  const auth = resolveAuth(projectRoot, 'remote.proxyJump.auth', block['auth'])
  const hostKeyFingerprint = optionalFingerprint('remote.proxyJump.hostKeyFingerprint', block['hostKeyFingerprint'])
  return {
    host,
    port,
    user,
    auth,
    ...(hostKeyFingerprint !== undefined ? { hostKeyFingerprint } : {}),
  }
}

/**
 * Load and validate `<projectRoot>/.dsh/config.yml` on every call.
 * Does NOT walk up or down directories.
 */
export async function loadRemoteConnection(projectRoot: string): Promise<RemoteConnection> {
  const configPath = join(projectRoot, '.dsh', 'config.yml')
  let content: string
  try {
    content = await readFile(configPath, 'utf8')
  } catch (err: unknown) {
    if (err instanceof Error && 'code' in err && (err as NodeJS.ErrnoException).code === 'ENOENT') {
      throw new RemoteError(
        `remote config not found at '${configPath}' (codex-remote only reads '<projectRoot>/.dsh/config.yml' and does not walk parent/child directories)`,
        'REMOTE_CONFIG_MISSING',
        { cause: err },
      )
    }
    throw new RemoteError(
      `cannot read '${configPath}': ${messageOf(err)}`,
      'REMOTE_CONFIG_INVALID',
      { cause: err },
    )
  }

  let parsed: unknown
  try {
    parsed = parseYaml(content)
  } catch (err: unknown) {
    throw new RemoteError(
      `cannot parse YAML in '${configPath}': ${messageOf(err)}`,
      'REMOTE_CONFIG_INVALID',
      { cause: err },
    )
  }

  if (typeof parsed !== 'object' || parsed === null || typeof (parsed as Record<string, unknown>)['remote'] !== 'object' || (parsed as Record<string, unknown>)['remote'] === null) {
    throw new RemoteError(
      `missing 'remote:' block in '${configPath}'`,
      'REMOTE_CONFIG_INVALID',
    )
  }

  const cfg = (parsed as Record<string, unknown>)['remote'] as Record<string, unknown>
  const host = requireNonEmptyString('remote.host', cfg['host'])
  const user = requireNonEmptyString('remote.user', cfg['user'])
  const remoteRoot = requireNonEmptyString('remote.remoteRoot', cfg['remoteRoot'])
  const port = optionalPositiveInt('remote.port', cfg['port'], 22)
  const connectTimeoutMs = optionalPositiveInt('remote.connectTimeoutMs', cfg['connectTimeoutMs'], DEFAULT_CONNECT_TIMEOUT_MS)
  const timeoutMs = cfg['timeoutMs'] === undefined ? undefined : optionalPositiveInt('remote.timeoutMs', cfg['timeoutMs'], 60_000)
  const maxTransferBytes = optionalPositiveInt('remote.maxTransferBytes', cfg['maxTransferBytes'], DEFAULT_MAX_TRANSFER_BYTES)
  const auth = resolveAuth(projectRoot, 'remote.auth', cfg['auth'])
  const hostKeyFingerprint = optionalFingerprint('remote.hostKeyFingerprint', cfg['hostKeyFingerprint'])
  const proxyJump = resolveProxyJump(projectRoot, cfg['proxyJump'])

  return {
    projectRoot,
    configPath,
    knownHostsPath: knownHostsPathForProject(projectRoot),
    host,
    port,
    user,
    auth,
    remoteRoot,
    connectTimeoutMs,
    ...(timeoutMs !== undefined ? { timeoutMs } : {}),
    maxTransferBytes,
    ...(hostKeyFingerprint !== undefined ? { hostKeyFingerprint } : {}),
    ...(proxyJump !== undefined ? { proxyJump } : {}),
  }
}

/** Stable pool key reflecting every connection-affecting field. */
export function connectionPoolKey(conn: RemoteConnection): string {
  const authKey = conn.auth.kind === 'key' ? `key:${conn.auth.keyPath}` : 'agent'
  const jumpKey =
    conn.proxyJump === undefined
      ? ''
      : `|jump:${conn.proxyJump.host}:${conn.proxyJump.port}|${conn.proxyJump.user}|${
          conn.proxyJump.auth.kind === 'key' ? `key:${conn.proxyJump.auth.keyPath}` : 'agent'
        }|fp:${conn.proxyJump.hostKeyFingerprint ?? ''}`
  return `${conn.projectRoot}|${conn.host}:${conn.port}|${conn.user}|${authKey}|fp:${conn.hostKeyFingerprint ?? ''}${jumpKey}`
}
