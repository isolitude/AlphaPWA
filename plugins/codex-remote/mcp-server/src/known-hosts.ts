/**
 * Host key verification with explicit pinning priority and Trust-On-First-Use
 * (TOFU) persisted into `<projectRoot>/.dsh/known_hosts.json`.
 */

import { createHash, randomUUID } from 'node:crypto'
import { mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { RemoteError, messageOf } from './errors.ts'

export interface KnownHostEntry {
  fingerprint: string
  firstSeenAt: string
}

export interface KnownHostsStore {
  version: 1
  hosts: Record<string, KnownHostEntry>
}

export type HostKeyVerifyOutcome =
  | { status: 'pinned'; fingerprint: string }
  | { status: 'verified_tofu'; fingerprint: string }
  | { status: 'newly_trusted'; fingerprint: string; keyId: string }

export function fingerprintSha256Base64(hostKey: Buffer): string {
  return createHash('sha256').update(hostKey).digest('base64')
}

export function knownHostsPathForProject(projectRoot: string): string {
  return join(projectRoot, '.dsh', 'known_hosts.json')
}

export function readKnownHostsStore(knownHostsPath: string): KnownHostsStore {
  let raw: string
  try {
    raw = readFileSync(knownHostsPath, 'utf8')
  } catch (err: unknown) {
    if (err instanceof Error && 'code' in err && (err as NodeJS.ErrnoException).code === 'ENOENT') {
      return { version: 1, hosts: {} }
    }
    throw new RemoteError(
      `cannot read '${knownHostsPath}': ${messageOf(err)}`,
      'REMOTE_HOST_KEY_MISMATCH',
      { cause: err },
    )
  }

  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch (err: unknown) {
    throw new RemoteError(
      `corrupted known_hosts file '${knownHostsPath}': ${messageOf(err)}`,
      'REMOTE_HOST_KEY_MISMATCH',
      { cause: err },
    )
  }

  if (
    typeof parsed !== 'object' ||
    parsed === null ||
    typeof (parsed as Record<string, unknown>)['hosts'] !== 'object' ||
    (parsed as Record<string, unknown>)['hosts'] === null
  ) {
    throw new RemoteError(
      `invalid schema in '${knownHostsPath}': expected { version: 1, hosts: { ... } }`,
      'REMOTE_HOST_KEY_MISMATCH',
    )
  }

  const hostsObj = (parsed as { hosts: Record<string, unknown> }).hosts
  const hosts: Record<string, KnownHostEntry> = {}
  for (const [key, entry] of Object.entries(hostsObj)) {
    if (
      typeof entry === 'object' &&
      entry !== null &&
      typeof (entry as Record<string, unknown>)['fingerprint'] === 'string'
    ) {
      hosts[key] = {
        fingerprint: (entry as { fingerprint: string }).fingerprint,
        firstSeenAt:
          typeof (entry as Record<string, unknown>)['firstSeenAt'] === 'string'
            ? (entry as { firstSeenAt: string }).firstSeenAt
            : '',
      }
    }
  }
  return { version: 1, hosts }
}

function writeKnownHostsStoreAtomic(knownHostsPath: string, store: KnownHostsStore): void {
  const dir = dirname(knownHostsPath)
  mkdirSync(dir, { recursive: true })
  const tmp = `${knownHostsPath}.tmp-${randomUUID()}`
  try {
    writeFileSync(tmp, `${JSON.stringify(store, null, 2)}\n`, { encoding: 'utf8', mode: 0o600 })
    renameSync(tmp, knownHostsPath)
  } catch (err: unknown) {
    try {
      unlinkSync(tmp)
    } catch {
      /* best-effort cleanup */
    }
    throw new RemoteError(
      `cannot write '${knownHostsPath}': ${messageOf(err)}`,
      'REMOTE_HOST_KEY_MISMATCH',
      { cause: err },
    )
  }
}

export interface VerifyHostKeyParams {
  host: string
  port: number
  role: 'target' | 'proxyJump'
  keyBuffer: Buffer
  configuredFingerprint?: string
  knownHostsPath: string
}

/**
 * Verify a server host key during SSH handshake.
 *
 * 1. If `hostKeyFingerprint` is configured in `.dsh/config.yml`, verify strictly against it.
 * 2. Otherwise check `<projectRoot>/.dsh/known_hosts.json`:
 *    - If absent for `host:port`, record the observed fingerprint on first use.
 *    - If present and different, abort immediately with an explicit mismatch error.
 */
export function verifyOrTrustHostKey(params: VerifyHostKeyParams): HostKeyVerifyOutcome {
  const actual = fingerprintSha256Base64(params.keyBuffer)
  const keyId = `${params.host}:${params.port}`

  if (params.configuredFingerprint !== undefined && params.configuredFingerprint.length > 0) {
    if (actual !== params.configuredFingerprint) {
      throw new RemoteError(
        `HOST KEY VERIFICATION FAILED for ${params.role} '${keyId}'! ` +
          `Expected pinned fingerprint '${params.configuredFingerprint}' (from .dsh/config.yml), ` +
          `but server presented '${actual}'. Connection aborted to prevent potential MITM. ` +
          `Verify the server host key with your administrator before updating .dsh/config.yml.`,
        'REMOTE_HOST_KEY_MISMATCH',
      )
    }
    return { status: 'pinned', fingerprint: actual }
  }

  const store = readKnownHostsStore(params.knownHostsPath)
  const existing = store.hosts[keyId]
  if (existing !== undefined) {
    if (existing.fingerprint !== actual) {
      throw new RemoteError(
        `HOST KEY CHANGED for ${params.role} '${keyId}'! ` +
          `Expected '${existing.fingerprint}' (recorded in ${params.knownHostsPath}), ` +
          `but server presented '${actual}'. Connection aborted immediately! ` +
          `If the host key was legitimately rotated, ask the user to inspect and remove '${keyId}' from '${params.knownHostsPath}'.`,
        'REMOTE_HOST_KEY_MISMATCH',
      )
    }
    return { status: 'verified_tofu', fingerprint: actual }
  }

  store.hosts[keyId] = {
    fingerprint: actual,
    firstSeenAt: new Date().toISOString(),
  }
  writeKnownHostsStoreAtomic(params.knownHostsPath, store)
  return { status: 'newly_trusted', fingerprint: actual, keyId }
}
