/**
 * Host-key trust for the remote plugin: an explicitly pinned fingerprint wins,
 * otherwise the first key seen for a `host:port` is recorded in the project's
 * `.dsh/known_hosts.json` and every later connection must present that same key.
 * A changed key is a hard failure — this module never rewrites a recorded entry.
 * @module dsh-remote/known-hosts
 */

import { createHash, randomUUID } from 'node:crypto'
import { mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { RemoteError } from './types.ts'

/** One recorded host key. */
export interface KnownHostEntry {
  /** SHA256 of the server host key, base64 (no `SHA256:` prefix). */
  fingerprint: string
  /** ISO timestamp of the first successful verification. */
  firstSeenAt: string
}

/** The whole on-disk store; `version` guards a future format change. */
export interface KnownHostsStore {
  version: 1
  /** Recorded entries keyed by `host:port`. */
  hosts: Record<string, KnownHostEntry>
}

/** How one host key was accepted. */
export type HostKeyVerifyOutcome =
  /** The configured pin matched. */
  | { status: 'pinned'; fingerprint: string }
  /** A previously recorded key matched. */
  | { status: 'verified_tofu'; fingerprint: string }
  /** The key was absent from the store and has just been recorded. */
  | { status: 'newly_trusted'; fingerprint: string; keyId: string }

/**
 * SHA256/base64 fingerprint of a raw host key, the form `ssh-keygen -lf` prints
 * after its `SHA256:` prefix.
 * @param hostKey - the raw host key as ssh2 reports it.
 * @returns the base64 digest without a prefix.
 */
export function fingerprintSha256Base64(hostKey: Buffer): string {
  return createHash('sha256').update(hostKey).digest('base64')
}

/**
 * Strip an optional `SHA256:` prefix from a configured fingerprint, so a value
 * copied from `ssh-keygen -lf` is accepted as written.
 * @param fingerprint - the configured value.
 * @returns the bare base64 digest.
 */
export function normalizeFingerprint(fingerprint: string): string {
  return fingerprint.trim().replace(/^SHA256:/i, '')
}

/**
 * Read the store, treating a missing file as empty and refusing to guess at a
 * damaged one: a corrupt store must not silently become an empty (trust-all) one.
 * @param knownHostsPath - absolute path of the store.
 * @returns the parsed store, empty when the file does not exist.
 * @throws {RemoteError} `REMOTE_HOST_KEY_MISMATCH` when the file cannot be read,
 *   parsed, or does not carry the expected top-level object.
 */
export function readKnownHostsStore(knownHostsPath: string): KnownHostsStore {
  let raw: string
  try {
    raw = readFileSync(knownHostsPath, 'utf8')
  } catch (cause) {
    if ((cause as NodeJS.ErrnoException).code === 'ENOENT') return { version: 1, hosts: {} }
    throw new RemoteError(
      `cannot read '${knownHostsPath}': ${cause instanceof Error ? cause.message : String(cause)}`,
      'REMOTE_HOST_KEY_MISMATCH',
      { cause },
    )
  }
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch (cause) {
    throw new RemoteError(
      `corrupted known-hosts file '${knownHostsPath}': ${cause instanceof Error ? cause.message : String(cause)}`,
      'REMOTE_HOST_KEY_MISMATCH',
      { cause },
    )
  }
  const hosts = typeof parsed === 'object' && parsed !== null
    ? (parsed as { hosts?: unknown }).hosts
    : undefined
  if (typeof hosts !== 'object' || hosts === null) {
    throw new RemoteError(
      `invalid known-hosts file '${knownHostsPath}': expected {"version":1,"hosts":{...}}`,
      'REMOTE_HOST_KEY_MISMATCH',
    )
  }
  const store: KnownHostsStore = { version: 1, hosts: {} }
  for (const [keyId, entry] of Object.entries(hosts as Record<string, unknown>)) {
    if (typeof entry !== 'object' || entry === null) continue
    const fingerprint = (entry as { fingerprint?: unknown }).fingerprint
    if (typeof fingerprint !== 'string') continue
    const firstSeenAt = (entry as { firstSeenAt?: unknown }).firstSeenAt
    store.hosts[keyId] = {
      fingerprint,
      firstSeenAt: typeof firstSeenAt === 'string' ? firstSeenAt : '',
    }
  }
  return store
}

/**
 * Replace the store atomically (temp file + rename) with owner-only permissions.
 * @param knownHostsPath - absolute path of the store.
 * @param store - the complete new content.
 * @throws {RemoteError} `REMOTE_HOST_KEY_MISMATCH` when the file cannot be written.
 */
export function writeKnownHostsStoreAtomic(knownHostsPath: string, store: KnownHostsStore): void {
  const tmp = `${knownHostsPath}.tmp-${randomUUID()}`
  try {
    mkdirSync(dirname(knownHostsPath), { recursive: true })
    writeFileSync(tmp, `${JSON.stringify(store, null, 2)}\n`, { encoding: 'utf8', mode: 0o600 })
    renameSync(tmp, knownHostsPath)
  } catch (cause) {
    try {
      unlinkSync(tmp)
    } catch {
      /* the temp file never existed, or is already gone; the write error below is the report */
    }
    throw new RemoteError(
      `cannot record the host key in '${knownHostsPath}': ${cause instanceof Error ? cause.message : String(cause)}`,
      'REMOTE_HOST_KEY_MISMATCH',
      { cause },
    )
  }
}

/** Which hop of a connection is being verified. */
export type HostKeyRole = 'target' | 'proxyJump'

/** One host-key verification request. */
export interface VerifyHostKeyParams {
  /** Host being connected to. */
  host: string
  /** Port being connected to. */
  port: number
  /** Whether this hop is the target or the jump host, for diagnostics. */
  role: HostKeyRole
  /** The raw key the server presented. */
  keyBuffer: Buffer
  /** An explicitly configured pin, when the project set one. */
  configuredFingerprint?: string | undefined
  /** Absolute path of the project's `known_hosts.json`. */
  knownHostsPath: string
}

/**
 * Decide whether a host key may be accepted for this connection.
 *
 * A configured {@link VerifyHostKeyParams.configuredFingerprint} is authoritative:
 * a mismatch fails and nothing is recorded. Without one the store decides —
 * unknown means record-and-accept (trust on first use), different means fail.
 * @param params - the hop, the presented key, and the project store.
 * @returns which rule accepted the key.
 * @throws {RemoteError} `REMOTE_HOST_KEY_MISMATCH` when the key differs from the
 *   pin or from the recorded entry, or when the store cannot be read or written.
 */
export function verifyOrTrustHostKey(params: VerifyHostKeyParams): HostKeyVerifyOutcome {
  const actual = fingerprintSha256Base64(params.keyBuffer)
  const keyId = `${params.host}:${params.port}`
  const pinned = params.configuredFingerprint === undefined
    ? undefined
    : normalizeFingerprint(params.configuredFingerprint)
  if (pinned !== undefined && pinned.length > 0) {
    if (actual !== pinned) {
      throw new RemoteError(
        `host key verification failed for ${params.role} '${keyId}': the configuration pins `
        + `'${pinned}' but the server presented '${actual}'. The connection was refused. `
        + `Check the server host key before changing hostKeyFingerprint in .dsh/config.yml.`,
        'REMOTE_HOST_KEY_MISMATCH',
      )
    }
    return { status: 'pinned', fingerprint: actual }
  }
  const store = readKnownHostsStore(params.knownHostsPath)
  const recorded = store.hosts[keyId]
  if (recorded !== undefined) {
    if (recorded.fingerprint !== actual) {
      throw new RemoteError(
        `host key CHANGED for ${params.role} '${keyId}': '${recorded.fingerprint}' was recorded `
        + `(${recorded.firstSeenAt || 'unknown time'}) in ${params.knownHostsPath}, but the server `
        + `presented '${actual}'. The connection was refused. If the host key was rotated `
        + `deliberately, ask the user to remove that entry from ${params.knownHostsPath}.`,
        'REMOTE_HOST_KEY_MISMATCH',
      )
    }
    return { status: 'verified_tofu', fingerprint: actual }
  }
  store.hosts[keyId] = { fingerprint: actual, firstSeenAt: new Date().toISOString() }
  writeKnownHostsStoreAtomic(params.knownHostsPath, store)
  return { status: 'newly_trusted', fingerprint: actual, keyId }
}
