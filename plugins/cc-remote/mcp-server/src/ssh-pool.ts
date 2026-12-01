/**
 * SSH2 connection pool, process-group runner, and atomic SFTP file/transfer
 * operations adapted for cc-remote.
 */

import { randomUUID } from 'node:crypto'
import { createReadStream, createWriteStream } from 'node:fs'
import { mkdir as localMkdir, readFile, rename as localRename, stat as localStat, unlink as localUnlink } from 'node:fs/promises'
import { dirname, posix } from 'node:path'
import { Client } from 'ssh2'
import type { ClientChannel, ConnectConfig, SFTPWrapper, Stats } from 'ssh2'
import { connectionPoolKey } from './config.ts'
import type { RemoteAuth, RemoteConnection } from './config.ts'
import { RemoteError, messageOf, resolveRemoteCwd, resolveRemotePath } from './errors.ts'
import { verifyOrTrustHostKey } from './known-hosts.ts'
import { ReadLedger, sameFingerprint } from './read-ledger.ts'
import type { HostKeyVerifyOutcome } from './known-hosts.ts'

export const DEFAULT_IDLE_TIMEOUT_MS = 60_000
export const DEFAULT_KEEPALIVE_INTERVAL_MS = 60_000
export const DEFAULT_KEEPALIVE_COUNT_MAX = 3
export const DEFAULT_MAX_OUTPUT_BYTES = 256 * 1024
export const DEFAULT_MAX_READ_BYTES = 16 * 1024 * 1024
export const DEFAULT_GRACE_MS = 3_000

export const READ_MAX_LINES_PER_CALL = 2000
export const READ_MAX_BYTES_PER_CALL = 65_536

export interface SshPoolOptions {
  idleTimeoutMs?: number
  keepaliveIntervalMs?: number
  keepaliveCountMax?: number
  maxOutputBytes?: number
  maxReadBytes?: number
  graceMs?: number
}

export interface RemoteRunResult {
  exitCode: number | null
  signal: string | null
  stdout: string
  stderr: string
  timedOut: boolean
}

export interface RemoteReadWindowResult {
  path: string
  resolvedPath: string
  /** Lines already rendered as `<line number>→<text>` rows (cat -n style), joined by newline. */
  text: string
  totalLines: number
  startLine: number
  /** Last line included in `text` (startLine - 1 when nothing was returned). */
  endLine: number
  /** True when the per-call line or byte cap cut the window short of what was requested. */
  capped: boolean
  /** True when a single line exceeded the byte cap and was cut. */
  lineTruncated: boolean
}

export interface RemoteWriteResult {
  path: string
  created: boolean
}

export interface RemoteEditResult {
  path: string
  occurrences: number
  /** True when the file changed on disk after the last remote_read (the edit still matched exactly). */
  changedSinceRead: boolean
}

export interface RemoteTransferResult {
  localPath: string
  remotePath: string
  bytes: number
}

interface PooledClient {
  readonly client: Client
  readonly jump: { readonly client: Client; readonly stream: ClientChannel } | undefined
  sftp: SFTPWrapper | undefined
  idleTimer: NodeJS.Timeout | undefined
  readonly poolKey: string
  activeRefs: number
  closed: boolean
}

/** Bounded incrementally readable ring buffer for detached stream output. */
export class StreamTail {
  private readonly chunks: Buffer[] = []
  private readonly maxBytes: number
  private _total = 0
  private readonly decoder = new TextDecoder('utf-8')

  constructor(maxBytes: number = DEFAULT_MAX_OUTPUT_BYTES) {
    this.maxBytes = maxBytes
  }

  get total(): number {
    return this._total
  }

  push(chunk: Buffer): void {
    if (chunk.byteLength === 0) return
    this.chunks.push(chunk)
    this._total += chunk.byteLength
    this.trim()
  }

  private trim(): void {
    let retained = 0
    for (const part of this.chunks) retained += part.byteLength
    while (retained > this.maxBytes && this.chunks.length > 1) {
      const dropped = this.chunks.shift()
      if (dropped === undefined) break
      retained -= dropped.byteLength
    }
  }

  readFrom(fromByte: number): { text: string; nextOffset: number; lossy: boolean } {
    let retained = 0
    for (const part of this.chunks) retained += part.byteLength
    const windowStart = this._total - retained
    const lossy = fromByte < windowStart
    const buffer = Buffer.concat(this.chunks)
    const slice = lossy ? buffer : buffer.subarray(Math.max(0, fromByte - windowStart))
    return {
      text: this.decoder.decode(slice),
      nextOffset: this._total,
      lossy,
    }
  }

  tailText(maxChars: number = 4000): string {
    const full = this.readFrom(0).text
    if (full.length <= maxChars) return full
    return `...(truncated earlier output)...\n${full.slice(-maxChars)}`
  }
}

export interface LiveRemoteProcess {
  readonly stdout: StreamTail
  readonly stderr: StreamTail
  readonly done: Promise<RemoteRunResult>
  kill: () => void
}

async function buildAuthConfig(auth: RemoteAuth): Promise<ConnectConfig> {
  if (auth.kind === 'key') {
    let privateKey: Buffer
    try {
      privateKey = await readFile(auth.keyPath)
    } catch (cause) {
      throw new RemoteError(
        `cannot read SSH private key '${auth.keyPath}': ${messageOf(cause)}`,
        'REMOTE_AUTH_FAILED',
        { cause },
      )
    }
    return { privateKey }
  }
  const sock = process.env['SSH_AUTH_SOCK']
  if (!sock) {
    throw new RemoteError(
      `auth.kind is 'agent' but SSH_AUTH_SOCK is not set in environment`,
      'REMOTE_AUTH_FAILED',
    )
  }
  return { agent: sock }
}

function classifyConnectError(cause: unknown, host: string, user: string, port: number): RemoteError {
  if (cause instanceof RemoteError) return cause
  const msg = messageOf(cause)
  if (/host key|handshake/i.test(msg)) {
    return new RemoteError(`host key verification failed for '${host}:${port}': ${msg}`, 'REMOTE_HOST_KEY_MISMATCH', { cause })
  }
  if (/(authentication|permission denied|all configured authentication methods failed)/i.test(msg)) {
    return new RemoteError(`SSH authentication failed for '${user}@${host}:${port}'`, 'REMOTE_AUTH_FAILED', { cause })
  }
  return new RemoteError(`cannot connect to '${user}@${host}:${port}': ${msg}`, 'REMOTE_CONNECT_FAILED', { cause })
}

function connectOne(params: {
  host: string
  port: number
  user: string
  auth: RemoteAuth
  role: 'target' | 'proxyJump'
  configuredFingerprint?: string
  knownHostsPath: string
  connectTimeoutMs: number
  keepaliveIntervalMs: number
  keepaliveCountMax: number
  sock?: ClientChannel
}): Promise<{ client: Client; outcome?: HostKeyVerifyOutcome }> {
  return new Promise((resolve, reject) => {
    const client = new Client()
    let verifierError: RemoteError | undefined
    let verifyOutcome: HostKeyVerifyOutcome | undefined

    const onError = (err: Error): void => {
      reject(verifierError ?? err)
    }
    const onReady = (): void => {
      client.removeListener('error', onError)
      resolve({ client, outcome: verifyOutcome })
    }
    client.on('error', onError)
    client.on('ready', onReady)

    buildAuthConfig(params.auth)
      .then((authCfg) => {
        client.connect({
          host: params.host,
          port: params.port,
          username: params.user,
          readyTimeout: params.connectTimeoutMs,
          keepaliveInterval: params.keepaliveIntervalMs,
          keepaliveCountMax: params.keepaliveCountMax,
          ...(params.sock !== undefined ? { sock: params.sock } : {}),
          ...authCfg,
          hostVerifier: (key: Buffer): boolean => {
            try {
              verifyOutcome = verifyOrTrustHostKey({
                host: params.host,
                port: params.port,
                role: params.role,
                keyBuffer: key,
                configuredFingerprint: params.configuredFingerprint,
                knownHostsPath: params.knownHostsPath,
              })
              return true
            } catch (err: unknown) {
              verifierError = err instanceof RemoteError
                ? err
                : new RemoteError(messageOf(err), 'REMOTE_HOST_KEY_MISMATCH', { cause: err })
              return false
            }
          },
        })
      })
      .catch((cause: unknown) => {
        client.end()
        reject(cause instanceof Error ? cause : new Error(messageOf(cause)))
      })
  })
}

function forwardThroughJump(client: Client, targetHost: string, targetPort: number): Promise<ClientChannel> {
  return new Promise((resolve, reject) => {
    client.forwardOut('127.0.0.1', 0, targetHost, targetPort, (err, stream) => {
      if (err) {
        reject(
          new RemoteError(
            `cannot forward through proxyJump to '${targetHost}:${targetPort}': ${messageOf(err)}`,
            'REMOTE_CONNECT_FAILED',
            { cause: err },
          ),
        )
      } else {
        resolve(stream)
      }
    })
  })
}

async function connectClient(
  connection: RemoteConnection,
  opts: Required<SshPoolOptions>,
): Promise<{
  client: Client
  jump?: { client: Client; stream: ClientChannel }
  newlyTrustedNotes: string[]
}> {
  const newlyTrustedNotes: string[] = []
  const jump = connection.proxyJump
  if (jump === undefined) {
    const res = await connectOne({
      host: connection.host,
      port: connection.port,
      user: connection.user,
      auth: connection.auth,
      role: 'target',
      configuredFingerprint: connection.hostKeyFingerprint,
      knownHostsPath: connection.knownHostsPath,
      connectTimeoutMs: connection.connectTimeoutMs,
      keepaliveIntervalMs: opts.keepaliveIntervalMs,
      keepaliveCountMax: opts.keepaliveCountMax,
    }).catch((cause: unknown) => {
      throw classifyConnectError(cause, connection.host, connection.user, connection.port)
    })
    if (res.outcome?.status === 'newly_trusted') {
      newlyTrustedNotes.push(`First connection to '${res.outcome.keyId}' trusted & pinned SHA256:${res.outcome.fingerprint} in ${connection.knownHostsPath}`)
    }
    return { client: res.client, newlyTrustedNotes }
  }

  let jumpRes: { client: Client; outcome?: HostKeyVerifyOutcome }
  try {
    jumpRes = await connectOne({
      host: jump.host,
      port: jump.port,
      user: jump.user,
      auth: jump.auth,
      role: 'proxyJump',
      configuredFingerprint: jump.hostKeyFingerprint,
      knownHostsPath: connection.knownHostsPath,
      connectTimeoutMs: connection.connectTimeoutMs,
      keepaliveIntervalMs: opts.keepaliveIntervalMs,
      keepaliveCountMax: opts.keepaliveCountMax,
    })
  } catch (cause) {
    throw classifyConnectError(cause, jump.host, jump.user, jump.port)
  }
  if (jumpRes.outcome?.status === 'newly_trusted') {
    newlyTrustedNotes.push(`First connection to proxyJump '${jumpRes.outcome.keyId}' trusted & pinned SHA256:${jumpRes.outcome.fingerprint} in ${connection.knownHostsPath}`)
  }

  let stream: ClientChannel
  try {
    stream = await forwardThroughJump(jumpRes.client, connection.host, connection.port)
  } catch (cause) {
    jumpRes.client.end()
    throw cause
  }

  let targetRes: { client: Client; outcome?: HostKeyVerifyOutcome }
  try {
    targetRes = await connectOne({
      host: connection.host,
      port: connection.port,
      user: connection.user,
      auth: connection.auth,
      role: 'target',
      configuredFingerprint: connection.hostKeyFingerprint,
      knownHostsPath: connection.knownHostsPath,
      connectTimeoutMs: connection.connectTimeoutMs,
      keepaliveIntervalMs: opts.keepaliveIntervalMs,
      keepaliveCountMax: opts.keepaliveCountMax,
      sock: stream,
    })
  } catch (cause) {
    stream.destroy()
    jumpRes.client.end()
    throw classifyConnectError(cause, connection.host, connection.user, connection.port)
  }
  if (targetRes.outcome?.status === 'newly_trusted') {
    newlyTrustedNotes.push(`First connection to '${targetRes.outcome.keyId}' trusted & pinned SHA256:${targetRes.outcome.fingerprint} in ${connection.knownHostsPath}`)
  }

  return {
    client: targetRes.client,
    jump: { client: jumpRes.client, stream },
    newlyTrustedNotes,
  }
}

function shellQuote(text: string): string {
  return `'${text.split("'").join("'\\''")}'`
}

const PGID_MARKER = '__CC_REMOTE_PGID__'

/**
 * Build a wrapper command that runs the decoded user command in `workdir`.
 *
 * Its first output line is `__CC_REMOTE_PGID__<pgid>`, which `startCommand` strips and keeps so a
 * stop request can signal the whole process group over a second exec channel. sshd does not
 * reliably act on SSH "signal" requests (OpenSSH 8.0 left the process running), and the command
 * must not inherit an ignored SIGTERM, so no `trap` is installed here.
 */
function buildExecWrapper(connection: RemoteConnection, command: string, workdir?: string): {
  execCmd: string
  stdinScript?: string
} {
  const cwd = shellQuote(resolveRemoteCwd(connection.remoteRoot, workdir))
  const encoded = Buffer.from(command, 'utf8').toString('base64')
  const inner = [
    `builtin cd -- ${cwd} || { printf 'cc-remote: cannot enter %s\\n' ${cwd} >&2; exit 1; }`,
    `__cc_cmd=$(printf '%s' ${shellQuote(encoded)} | base64 -d)`,
    `__cc_pg=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')`,
    `printf '${PGID_MARKER}%s\\n' "\${__cc_pg:-$$}"`,
    'bash -c \'eval "$1"\' _ "$__cc_cmd"',
    'exit "$?"',
  ].join('\n')

  // Keep under Linux MAX_ARG_STRLEN (~128 KiB); longer scripts arrive on stdin.
  if (Buffer.byteLength(inner, 'utf8') < 65_536) {
    return { execCmd: `bash -c ${shellQuote(inner)}` }
  }
  return {
    execCmd: 'bash -s',
    stdinScript: `${inner}\n`,
  }
}

function trackClose(channel: ClientChannel): { isClosed: () => boolean; wait: () => Promise<void> } {
  let closed = channel.destroyed
  if (!closed) channel.on('close', () => { closed = true })
  return {
    isClosed: () => closed,
    wait: () =>
      new Promise<void>((resolve) => {
        if (closed) resolve()
        else channel.on('close', () => { resolve() })
      }),
  }
}

async function terminateChannel(
  channel: ClientChannel,
  closing: { isClosed: () => boolean; wait: () => Promise<void> },
  graceMs: number,
): Promise<void> {
  if (closing.isClosed()) return
  channel.signal('TERM')
  let timer: NodeJS.Timeout | undefined
  const escalate = await new Promise<boolean>((resolve) => {
    timer = setTimeout(() => { resolve(true) }, graceMs)
    timer.unref()
    void closing.wait().then(() => { resolve(false) })
  })
  if (timer !== undefined) clearTimeout(timer)
  if (!escalate || closing.isClosed()) return
  channel.signal('KILL')
  channel.close()
  await closing.wait()
}

function classifySftpError(cause: unknown, path: string): RemoteError {
  if (cause instanceof RemoteError) return cause
  const msg = messageOf(cause)
  if (/(no such file|ENOENT|does not exist)/i.test(msg)) {
    return new RemoteError(`remote path '${path}' not found`, 'REMOTE_NOT_FOUND', { cause })
  }
  if (/(permission denied|EACCES)/i.test(msg)) {
    return new RemoteError(`permission denied for remote path '${path}'`, 'REMOTE_PERMISSION_DENIED', { cause })
  }
  if (/(already exists|EEXIST)/i.test(msg)) {
    return new RemoteError(`remote path '${path}' already exists`, 'REMOTE_ALREADY_EXISTS', { cause })
  }
  return new RemoteError(`remote I/O error on '${path}': ${msg}`, 'REMOTE_IO_ERROR', { cause })
}

function sftpStat(sftp: SFTPWrapper, path: string): Promise<Stats | undefined> {
  return new Promise((resolve, reject) => {
    sftp.stat(path, (err, stats) => {
      if (err) {
        const msg = messageOf(err)
        if (/(no such file|ENOENT|does not exist)/i.test(msg)) resolve(undefined)
        else reject(classifySftpError(err, path))
      } else {
        resolve(stats)
      }
    })
  })
}

async function sftpMkdirP(sftp: SFTPWrapper, dirPath: string): Promise<void> {
  const normalized = posix.normalize(dirPath)
  if (normalized === '/' || normalized === '.') return
  const existing = await sftpStat(sftp, normalized)
  if (existing !== undefined) return
  const parent = posix.dirname(normalized)
  if (parent !== normalized) {
    await sftpMkdirP(sftp, parent)
  }
  await new Promise<void>((resolve, reject) => {
    sftp.mkdir(normalized, (err) => {
      if (!err) {
        resolve()
        return
      }
      // Race-safe: verify if directory now exists
      void sftpStat(sftp, normalized).then(
        (stats) => {
          if (stats !== undefined) resolve()
          else reject(classifySftpError(err, normalized))
        },
        reject,
      )
    })
  })
}

function sftpReadAll(sftp: SFTPWrapper, path: string, maxBytes: number): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = []
    let bytes = 0
    const stream = sftp.createReadStream(path)
    stream.on('data', (chunk: Buffer) => {
      bytes += chunk.byteLength
      if (bytes > maxBytes) {
        stream.destroy(new RemoteError(`remote file '${path}' exceeds the ${maxBytes}-byte read cap`, 'REMOTE_TOO_LARGE'))
        return
      }
      chunks.push(chunk)
    })
    stream.on('end', () => { resolve(Buffer.concat(chunks)) })
    stream.on('error', (err: Error) => { reject(classifySftpError(err, path)) })
  })
}

function decodeUtf8Strict(buffer: Buffer, path: string): string {
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(buffer)
  } catch (cause) {
    throw new RemoteError(`remote file '${path}' is not valid UTF-8 text`, 'REMOTE_NOT_TEXT', { cause })
  }
}

function splitLines(text: string): string[] {
  if (text.length === 0) return []
  const parts = text.split('\n')
  if (parts.at(-1) === '') parts.pop()
  return parts
}

function sliceUtf8BytesSafely(buf: Buffer, byteOffset: number, maxBytes: number): { text: string; takenBytes: number } {
  if (byteOffset >= buf.byteLength) return { text: '', takenBytes: 0 }
  const end = Math.min(buf.byteLength, byteOffset + maxBytes)
  // Step back if `end` lands in the middle of a multi-byte UTF-8 sequence (continuation bytes 10xxxxxx)
  let safeEnd = end
  if (safeEnd < buf.byteLength) {
    while (safeEnd > byteOffset && (buf[safeEnd]! & 0b1100_0000) === 0b1000_0000) {
      safeEnd -= 1
    }
    if (safeEnd === byteOffset) safeEnd = end
  }
  return {
    text: buf.subarray(byteOffset, safeEnd).toString('utf8'),
    takenBytes: safeEnd - byteOffset,
  }
}

function sftpPublishTemp(sftp: SFTPWrapper, tmp: string, target: string): Promise<void> {
  const publish = (): Promise<void> =>
    new Promise((resolve, reject) => {
      sftp.rename(tmp, target, (err: Error | null | undefined) => {
        if (err) {
          sftp.unlink(tmp, () => {})
          reject(classifySftpError(err, target))
          return
        }
        resolve()
      })
    })
  const posixRename = (sftp as unknown as Record<string, unknown>)['ext_openssh_rename']
  if (typeof posixRename === 'function') {
    return new Promise<void>((resolve, reject) => {
      try {
        ;(posixRename as (a: string, b: string, cb: (err?: Error | null) => void) => void).call(
          sftp,
          tmp,
          target,
          (err) => {
            if (!err) resolve()
            else sftp.unlink(target, () => { publish().then(resolve, reject) })
          },
        )
      } catch {
        sftp.unlink(target, () => { publish().then(resolve, reject) })
      }
    })
  }
  return new Promise<void>((resolve, reject) => {
    sftp.unlink(target, () => { publish().then(resolve, reject) })
  })
}

function sftpWriteAtomic(sftp: SFTPWrapper, path: string, content: Buffer): Promise<void> {
  const tmp = `${path}.cc-tmp-${randomUUID()}`
  return new Promise((resolve, reject) => {
    const out = sftp.createWriteStream(tmp)
    out.on('close', () => {
      sftpPublishTemp(sftp, tmp, path).then(resolve, reject)
    })
    out.on('error', (err: Error) => {
      sftp.unlink(tmp, () => {})
      reject(classifySftpError(err, tmp))
    })
    out.end(content)
  })
}

function sftpPutAtomic(sftp: SFTPWrapper, remotePath: string, localPath: string): Promise<number> {
  const tmp = `${remotePath}.cc-tmp-${randomUUID()}`
  return new Promise((resolve, reject) => {
    const source = createReadStream(localPath)
    const out = sftp.createWriteStream(tmp)
    let bytes = 0
    source.on('data', (chunk: string | Buffer) => { bytes += Buffer.byteLength(chunk) })
    out.on('close', () => {
      sftpPublishTemp(sftp, tmp, remotePath).then(() => { resolve(bytes) }, reject)
    })
    out.on('error', (err: Error) => {
      source.destroy()
      sftp.unlink(tmp, () => {})
      reject(classifySftpError(err, tmp))
    })
    source.on('error', (err: Error) => {
      out.destroy()
      reject(new RemoteError(`cannot read local file '${localPath}': ${err.message}`, 'LOCAL_NOT_FOUND', { cause: err }))
    })
    source.pipe(out)
  })
}

function sftpGetAtomic(sftp: SFTPWrapper, remotePath: string, localPath: string): Promise<number> {
  const tmp = `${localPath}.cc-tmp-${randomUUID()}`
  return new Promise((resolve, reject) => {
    const out = createWriteStream(tmp)
    const source = sftp.createReadStream(remotePath)
    let bytes = 0
    source.on('data', (chunk: string | Buffer) => { bytes += Buffer.byteLength(chunk) })
    out.on('close', () => {
      localRename(tmp, localPath)
        .then(() => { resolve(bytes) })
        .catch((err: unknown) => {
          reject(new RemoteError(`cannot publish local file '${localPath}': ${messageOf(err)}`, 'LOCAL_PERMISSION_DENIED', { cause: err }))
        })
    })
    out.on('error', (err: Error) => {
      source.destroy()
      void localUnlink(tmp).catch(() => {})
      reject(new RemoteError(`cannot write local file '${localPath}': ${err.message}`, 'LOCAL_PERMISSION_DENIED', { cause: err }))
    })
    source.on('error', (err: Error) => {
      out.destroy()
      void localUnlink(tmp).catch(() => {})
      reject(classifySftpError(err, remotePath))
    })
    source.pipe(out)
  })
}

function sftpOf(pooled: PooledClient): Promise<SFTPWrapper> {
  if (pooled.sftp !== undefined) return Promise.resolve(pooled.sftp)
  return new Promise((resolve, reject) => {
    pooled.client.sftp((err, sftp) => {
      if (err) reject(new RemoteError(`cannot open SFTP channel: ${err.message}`, 'REMOTE_IO_ERROR', { cause: err }))
      else {
        pooled.sftp = sftp
        resolve(sftp)
      }
    })
  })
}

function freePooled(pooled: PooledClient): void {
  if (pooled.idleTimer !== undefined) clearTimeout(pooled.idleTimer)
  pooled.client.end()
  if (pooled.jump !== undefined) {
    pooled.jump.stream.destroy()
    pooled.jump.client.end()
  }
}

export class SshPool {
  private readonly pool = new Map<string, PooledClient>()
  readonly ledger = new ReadLedger()
  private readonly opts: Required<SshPoolOptions>

  constructor(options: SshPoolOptions = {}) {
    this.opts = {
      idleTimeoutMs: options.idleTimeoutMs ?? DEFAULT_IDLE_TIMEOUT_MS,
      keepaliveIntervalMs: options.keepaliveIntervalMs ?? DEFAULT_KEEPALIVE_INTERVAL_MS,
      keepaliveCountMax: options.keepaliveCountMax ?? DEFAULT_KEEPALIVE_COUNT_MAX,
      maxOutputBytes: options.maxOutputBytes ?? DEFAULT_MAX_OUTPUT_BYTES,
      maxReadBytes: options.maxReadBytes ?? DEFAULT_MAX_READ_BYTES,
      graceMs: options.graceMs ?? DEFAULT_GRACE_MS,
    }
  }

  dispose(): void {
    for (const pooled of this.pool.values()) freePooled(pooled)
    this.pool.clear()
    this.ledger.clear()
  }

  private async acquire(connection: RemoteConnection): Promise<{ pooled: PooledClient; notes: string[] }> {
    const key = connectionPoolKey(connection)
    const existing = this.pool.get(key)
    if (existing !== undefined && !existing.closed) {
      if (existing.idleTimer !== undefined) {
        clearTimeout(existing.idleTimer)
        existing.idleTimer = undefined
      }
      existing.activeRefs += 1
      return { pooled: existing, notes: [] }
    }
    if (existing !== undefined) {
      freePooled(existing)
      this.pool.delete(key)
    }

    const { client, jump, newlyTrustedNotes } = await connectClient(connection, this.opts)
    const pooled: PooledClient = {
      client,
      jump,
      sftp: undefined,
      idleTimer: undefined,
      poolKey: key,
      activeRefs: 1,
      closed: false,
    }
    client.on('close', () => { pooled.closed = true })
    client.on('error', () => { pooled.closed = true })
    if (jump !== undefined) {
      jump.client.on('error', () => { pooled.closed = true })
      jump.client.on('close', () => { pooled.closed = true })
    }
    this.pool.set(key, pooled)
    return { pooled, notes: newlyTrustedNotes }
  }

  private release(pooled: PooledClient): void {
    pooled.activeRefs = Math.max(0, pooled.activeRefs - 1)
    if (pooled.activeRefs > 0) return
    if (pooled.idleTimer !== undefined) clearTimeout(pooled.idleTimer)
    pooled.idleTimer = setTimeout(() => {
      const current = this.pool.get(pooled.poolKey)
      if (current === pooled && current.activeRefs === 0) {
        freePooled(current)
        this.pool.delete(pooled.poolKey)
      }
    }, this.opts.idleTimeoutMs)
    pooled.idleTimer.unref()
  }

  async startCommand(
    connection: RemoteConnection,
    request: { command: string; workdir?: string },
  ): Promise<{ process: LiveRemoteProcess; notes: string[] }> {
    const { pooled, notes } = await this.acquire(connection)
    const { execCmd, stdinScript } = buildExecWrapper(connection, request.command, request.workdir)
    let channel: ClientChannel
    try {
      channel = await new Promise<ClientChannel>((resolve, reject) => {
        pooled.client.exec(execCmd, (err, ch) => {
          if (err) reject(err)
          else resolve(ch)
        })
      })
    } catch (cause) {
      this.release(pooled)
      throw new RemoteError(`cannot open remote exec channel: ${messageOf(cause)}`, 'REMOTE_IO_ERROR', { cause })
    }

    const stdout = new StreamTail(this.opts.maxOutputBytes)
    const stderr = new StreamTail(this.opts.maxOutputBytes)
    let exitCode: number | null = null
    let signal: string | null = null
    const timedOut = false

    // The wrapper's first line reports the remote process group (see buildExecWrapper). Strip it
    // from the visible output and keep the id so a stop can signal the whole group.
    let remotePgid: number | undefined
    let headBuf: Buffer | undefined = Buffer.alloc(0)
    channel.stdout.on('data', (chunk: string | Buffer) => {
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)
      if (headBuf === undefined) {
        stdout.push(buf)
        return
      }
      headBuf = Buffer.concat([headBuf, buf])
      const nl = headBuf.indexOf(0x0a)
      if (nl === -1 && headBuf.byteLength < 128) return
      const firstLine = nl === -1 ? '' : headBuf.subarray(0, nl).toString('utf8')
      const m = new RegExp(`^${PGID_MARKER}(\\d+)$`).exec(firstLine)
      const rest = m !== null ? headBuf.subarray(nl + 1) : headBuf
      if (m !== null) remotePgid = Number(m[1])
      headBuf = undefined
      if (rest.byteLength > 0) stdout.push(rest)
    })
    channel.stderr.on('data', (chunk: string | Buffer) => {
      stderr.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk))
    })

    const closing = trackClose(channel)
    channel.on('exit', (code: number | null, sig: string | null) => {
      exitCode = code
      signal = sig ?? null
    })

    // Like the built-in Bash tool, the command gets no interactive stdin: close it so readers see EOF.
    if (stdinScript !== undefined) {
      channel.write(stdinScript)
    }
    channel.end()

    const done = (async (): Promise<RemoteRunResult> => {
      try {
        await closing.wait()
      } finally {
        if (headBuf !== undefined && headBuf.byteLength > 0) stdout.push(headBuf)
        headBuf = undefined
        this.release(pooled)
      }
      return {
        exitCode,
        signal,
        stdout: stdout.readFrom(0).text,
        stderr: stderr.readFrom(0).text,
        timedOut,
      }
    })()

    return {
      notes,
      process: {
        stdout,
        stderr,
        done,
        kill: () => {
          if (closing.isClosed()) return
          if (remotePgid === undefined) {
            void terminateChannel(channel, closing, this.opts.graceMs)
            return
          }
          // sshd does not reliably act on SSH "signal" requests, so signal the process group
          // from a second exec channel on the same connection, then ask the channel to close.
          const graceSec = Math.max(1, Math.ceil(this.opts.graceMs / 1000))
          const killCmd =
            `kill -TERM -- -${remotePgid} 2>/dev/null; sleep ${graceSec}; kill -KILL -- -${remotePgid} 2>/dev/null; exit 0`
          pooled.client.exec(killCmd, (err, killCh) => {
            if (err) {
              void terminateChannel(channel, closing, this.opts.graceMs)
              return
            }
            killCh.on('data', () => {})
            killCh.stderr.on('data', () => {})
          })
          void closing.wait().then(() => {})
        },
      },
    }
  }

  async readTextWindow(
    connection: RemoteConnection,
    request: { path: string; offset?: number; limit?: number },
  ): Promise<{ result: RemoteReadWindowResult; notes: string[] }> {
    const startLine = request.offset ?? 1
    if (!Number.isInteger(startLine) || startLine < 1) {
      throw new RemoteError('offset must be a positive 1-based line number', 'REMOTE_IO_ERROR')
    }
    const limit = request.limit ?? READ_MAX_LINES_PER_CALL
    if (!Number.isInteger(limit) || limit < 1) {
      throw new RemoteError('limit must be a positive integer', 'REMOTE_IO_ERROR')
    }
    const requestedEnd = startLine + limit - 1

    const { pooled, notes } = await this.acquire(connection)
    try {
      const sftp = await sftpOf(pooled)
      const resolvedPath = resolveRemotePath(connection.remoteRoot, request.path)
      const stats = await sftpStat(sftp, resolvedPath)
      if (stats === undefined) {
        throw new RemoteError(`remote path '${resolvedPath}' not found`, 'REMOTE_NOT_FOUND')
      }
      if (stats.isDirectory()) {
        throw new RemoteError(`remote path '${resolvedPath}' is a directory; use remote_bash with ls`, 'REMOTE_IO_ERROR')
      }
      const buffer = await sftpReadAll(sftp, resolvedPath, this.opts.maxReadBytes)
      const lines = splitLines(decodeUtf8Strict(buffer, resolvedPath))
      const totalLines = lines.length

      const rows: string[] = []
      let usedBytes = 0
      let lineTruncated = false
      let capped = false
      const lastWanted = Math.min(requestedEnd, totalLines)
      for (let n = startLine; n <= lastWanted; n += 1) {
        let row = `${String(n).padStart(6)}\u2192${lines[n - 1]!}`
        let rowBytes = Buffer.byteLength(row, 'utf8') + 1
        if (rows.length >= READ_MAX_LINES_PER_CALL) {
          capped = true
          break
        }
        if (usedBytes + rowBytes > READ_MAX_BYTES_PER_CALL) {
          if (rows.length > 0) {
            capped = true
            break
          }
          row = sliceUtf8BytesSafely(Buffer.from(row, 'utf8'), 0, READ_MAX_BYTES_PER_CALL - 1).text
          rowBytes = Buffer.byteLength(row, 'utf8') + 1
          lineTruncated = true
          capped = true
        }
        rows.push(row)
        usedBytes += rowBytes
      }

      // Lines remain after the returned window when the caller's own offset/limit stopped short too.
      // Only a read that reached end of file counts as having seen the whole file.
      const reachedEnd = startLine + rows.length - 1 >= totalLines
      if (!reachedEnd) capped = true
      if (startLine === 1 && reachedEnd && !lineTruncated) {
        this.ledger.record(ReadLedger.key(pooled.poolKey, resolvedPath), { size: stats.size, mtime: stats.mtime })
      }

      return {
        notes,
        result: {
          path: request.path,
          resolvedPath,
          text: rows.join('\n'),
          totalLines,
          startLine,
          endLine: startLine + rows.length - 1,
          capped,
          lineTruncated,
        },
      }
    } finally {
      this.release(pooled)
    }
  }

  async writeText(
    connection: RemoteConnection,
    request: { path: string; content: string },
  ): Promise<{ result: RemoteWriteResult; notes: string[] }> {
    const payload = Buffer.from(request.content, 'utf8')
    if (payload.byteLength > this.opts.maxReadBytes) {
      throw new RemoteError(`write payload exceeds ${this.opts.maxReadBytes}-byte limit`, 'REMOTE_TOO_LARGE')
    }

    const { pooled, notes } = await this.acquire(connection)
    try {
      const sftp = await sftpOf(pooled)
      const resolvedPath = resolveRemotePath(connection.remoteRoot, request.path)
      const ledgerKey = ReadLedger.key(pooled.poolKey, resolvedPath)
      const existing = await sftpStat(sftp, resolvedPath)
      if (existing !== undefined) {
        if (existing.isDirectory()) {
          throw new RemoteError(`remote path '${resolvedPath}' is a directory`, 'REMOTE_IO_ERROR')
        }
        const seen = this.ledger.get(ledgerKey)
        if (seen === undefined) {
          throw new RemoteError(
            `remote file '${resolvedPath}' already exists and has not been read in this session; call remote_read on it first`,
            'READ_REQUIRED',
          )
        }
        if (!sameFingerprint(seen, { size: existing.size, mtime: existing.mtime })) {
          throw new RemoteError(
            `remote file '${resolvedPath}' changed since it was last read; call remote_read again before overwriting`,
            'FILE_MODIFIED',
          )
        }
      }

      await sftpMkdirP(sftp, posix.dirname(resolvedPath))
      await sftpWriteAtomic(sftp, resolvedPath, payload)
      await this.recordCurrent(sftp, ledgerKey, resolvedPath)
      return { notes, result: { path: request.path, created: existing === undefined } }
    } finally {
      this.release(pooled)
    }
  }

  async editText(
    connection: RemoteConnection,
    request: { path: string; oldString: string; newString: string; replaceAll?: boolean },
  ): Promise<{ result: RemoteEditResult; notes: string[] }> {
    if (request.oldString.length === 0) {
      throw new RemoteError('old_string must be a non-empty string', 'REMOTE_IO_ERROR')
    }
    if (request.oldString === request.newString) {
      throw new RemoteError('old_string and new_string must differ', 'REMOTE_IO_ERROR')
    }

    const { pooled, notes } = await this.acquire(connection)
    try {
      const sftp = await sftpOf(pooled)
      const resolvedPath = resolveRemotePath(connection.remoteRoot, request.path)
      const ledgerKey = ReadLedger.key(pooled.poolKey, resolvedPath)
      const stats = await sftpStat(sftp, resolvedPath)
      if (stats === undefined) {
        throw new RemoteError(`remote path '${resolvedPath}' not found`, 'REMOTE_NOT_FOUND')
      }
      const seen = this.ledger.get(ledgerKey)
      if (seen === undefined) {
        throw new RemoteError(
          `remote file '${resolvedPath}' has not been read in this session; call remote_read on it first`,
          'READ_REQUIRED',
        )
      }
      const changedSinceRead = !sameFingerprint(seen, { size: stats.size, mtime: stats.mtime })

      const buffer = await sftpReadAll(sftp, resolvedPath, this.opts.maxReadBytes)
      const text = decodeUtf8Strict(buffer, resolvedPath)
      const parts = text.split(request.oldString)
      const occurrences = parts.length - 1
      if (occurrences === 0) {
        throw new RemoteError(
          changedSinceRead
            ? `old_string not found in '${resolvedPath}', which changed since it was last read; call remote_read again`
            : `old_string not found in '${resolvedPath}'`,
          'REMOTE_NOT_FOUND',
        )
      }
      if (occurrences > 1 && request.replaceAll !== true) {
        throw new RemoteError(
          `old_string appears ${occurrences} times in '${resolvedPath}'; add surrounding context to make it unique, or set replace_all: true`,
          'EDIT_NOT_UNIQUE',
        )
      }
      const updated =
        request.replaceAll === true
          ? parts.join(request.newString)
          : `${parts[0]!}${request.newString}${parts.slice(1).join(request.oldString)}`
      await sftpWriteAtomic(sftp, resolvedPath, Buffer.from(updated, 'utf8'))
      await this.recordCurrent(sftp, ledgerKey, resolvedPath)
      return {
        notes,
        result: { path: request.path, occurrences: request.replaceAll === true ? occurrences : 1, changedSinceRead },
      }
    } finally {
      this.release(pooled)
    }
  }

  /** After our own write, the file's new state counts as read so follow-up edits need no extra remote_read. */
  private async recordCurrent(sftp: SFTPWrapper, ledgerKey: string, resolvedPath: string): Promise<void> {
    const after = await sftpStat(sftp, resolvedPath)
    if (after !== undefined) this.ledger.record(ledgerKey, { size: after.size, mtime: after.mtime })
  }

  async pushFile(
    connection: RemoteConnection,
    request: { localPath: string; remotePath: string; overwrite?: boolean },
  ): Promise<{ result: RemoteTransferResult; notes: string[] }> {
    let stats: Awaited<ReturnType<typeof localStat>>
    try {
      stats = await localStat(request.localPath)
    } catch (cause) {
      throw new RemoteError(`local file '${request.localPath}' not found`, 'LOCAL_NOT_FOUND', { cause })
    }
    if (!stats.isFile()) {
      throw new RemoteError(`local path '${request.localPath}' is not a regular file`, 'LOCAL_NOT_FOUND')
    }
    if (stats.size > connection.maxTransferBytes) {
      throw new RemoteError(
        `local file '${request.localPath}' is ${stats.size} bytes, exceeding maxTransferBytes (${connection.maxTransferBytes})`,
        'REMOTE_TOO_LARGE',
      )
    }

    const { pooled, notes } = await this.acquire(connection)
    try {
      const sftp = await sftpOf(pooled)
      const resolvedRemote = resolveRemotePath(connection.remoteRoot, request.remotePath)
      const existing = await sftpStat(sftp, resolvedRemote)
      if (existing !== undefined && request.overwrite !== true) {
        throw new RemoteError(
          `remote file '${resolvedRemote}' already exists; set overwrite: true to replace it`,
          'REMOTE_ALREADY_EXISTS',
        )
      }
      await sftpMkdirP(sftp, posix.dirname(resolvedRemote))
      const bytes = await sftpPutAtomic(sftp, resolvedRemote, request.localPath)
      return {
        notes,
        result: { localPath: request.localPath, remotePath: request.remotePath, bytes },
      }
    } finally {
      this.release(pooled)
    }
  }

  async pullFile(
    connection: RemoteConnection,
    request: { remotePath: string; localPath: string; overwrite?: boolean },
  ): Promise<{ result: RemoteTransferResult; notes: string[] }> {
    const { pooled, notes } = await this.acquire(connection)
    try {
      const sftp = await sftpOf(pooled)
      const resolvedRemote = resolveRemotePath(connection.remoteRoot, request.remotePath)
      const remoteStats = await sftpStat(sftp, resolvedRemote)
      if (remoteStats === undefined) {
        throw new RemoteError(`remote file '${resolvedRemote}' not found`, 'REMOTE_NOT_FOUND')
      }
      if (remoteStats.size > connection.maxTransferBytes) {
        throw new RemoteError(
          `remote file '${resolvedRemote}' is ${remoteStats.size} bytes, exceeding maxTransferBytes (${connection.maxTransferBytes})`,
          'REMOTE_TOO_LARGE',
        )
      }

      let localExists = false
      try {
        await localStat(request.localPath)
        localExists = true
      } catch {
        localExists = false
      }
      if (localExists && request.overwrite !== true) {
        throw new RemoteError(
          `local file '${request.localPath}' already exists; set overwrite: true to replace it`,
          'LOCAL_ALREADY_EXISTS',
        )
      }

      await localMkdir(dirname(request.localPath), { recursive: true })
      const bytes = await sftpGetAtomic(sftp, resolvedRemote, request.localPath)
      return {
        notes,
        result: { localPath: request.localPath, remotePath: request.remotePath, bytes },
      }
    } finally {
      this.release(pooled)
    }
  }
}
