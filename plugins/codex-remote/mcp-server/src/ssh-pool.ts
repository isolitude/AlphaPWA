/**
 * SSH2 connection pool, process-group runner, and atomic SFTP file/transfer
 * operations adapted for codex-remote.
 */

import { randomUUID } from 'node:crypto'
import { createReadStream, createWriteStream } from 'node:fs'
import { mkdir as localMkdir, readFile, rename as localRename, stat as localStat, unlink as localUnlink } from 'node:fs/promises'
import { dirname, posix } from 'node:path'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import { Client } from 'ssh2'
import type { ClientChannel, ConnectConfig, SFTPWrapper, Stats } from 'ssh2'
import { connectionPoolKey } from './config.ts'
import type { RemoteAuth, RemoteConnection } from './config.ts'
import { RemoteError, messageOf, resolveRemoteCwd, resolveRemotePath } from './errors.ts'
import { verifyOrTrustHostKey } from './known-hosts.ts'
import { parsePatch, updateText } from './patch.ts'
import type { HostKeyVerifyOutcome } from './known-hosts.ts'

export const DEFAULT_IDLE_TIMEOUT_MS = 60_000
export const DEFAULT_KEEPALIVE_INTERVAL_MS = 60_000
export const DEFAULT_KEEPALIVE_COUNT_MAX = 3
export const DEFAULT_MAX_OUTPUT_BYTES = 256 * 1024
export const DEFAULT_MAX_READ_BYTES = 16 * 1024 * 1024
export const DEFAULT_GRACE_MS = 3_000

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
    if (retained > this.maxBytes && this.chunks[0]) {
      this.chunks[0] = this.chunks[0].subarray(retained - this.maxBytes)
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
  sendInput: (data: string) => void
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

const PGID_MARKER = '__CODEX_REMOTE_PGID__'

/**
 * Build a wrapper command that runs the decoded user command in `workdir`.
 *
 * Its first output line is `__CODEX_REMOTE_PGID__<pgid>`, which `startCommand` strips and keeps so a
 * stop request can signal the whole process group over a second exec channel. sshd does not
 * reliably act on SSH "signal" requests (OpenSSH 8.0 left the process running), and the command
 * must not inherit an ignored SIGTERM, so no `trap` is installed here.
 */
function buildExecWrapper(connection: RemoteConnection, command: string, workdir?: string, shell = "/bin/bash", login = true): {
  execCmd: string
  stdinScript?: string
} {
  const cwd = shellQuote(resolveRemoteCwd(connection.remoteRoot, workdir))
  const encoded = Buffer.from(command, 'utf8').toString('base64')
  const inner = [
    `builtin cd -- ${cwd} || { printf 'codex-remote: cannot enter %s\\n' ${cwd} >&2; exit 1; }`,
    `__codex_cmd=$(printf '%s' ${shellQuote(encoded)} | base64 -d)`,
    `__codex_pg=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')`,
    `printf '${PGID_MARKER}%s\\n' "\${__codex_pg:-$$}"`,
    `exec ${shellQuote(shell)} ${login ? "-lc" : "-c"} "$__codex_cmd"`,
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
            else publish().then(resolve, reject)
          },
        )
      } catch {
        publish().then(resolve, reject)
      }
    })
  }
  return publish()
}

async function sftpWriteAtomic(sftp: SFTPWrapper, path: string, content: Buffer, mode?: number): Promise<void> {
  const tmp = `${path}.codex-tmp-${randomUUID()}`
  try {
    await pipeline(Readable.from([content]), sftp.createWriteStream(tmp, { mode: mode === undefined ? 0o644 : mode & 0o777 }))
    await sftpPublishTemp(sftp, tmp, path)
  } catch (err) {
    sftp.unlink(tmp, () => {})
    throw classifySftpError(err, path)
  }
}

async function sftpPutAtomic(sftp: SFTPWrapper, remotePath: string, localPath: string): Promise<number> {
  const tmp = `${remotePath}.codex-tmp-${randomUUID()}`
  const source = createReadStream(localPath)
  let bytes = 0
  source.on('data', (chunk: string | Buffer) => { bytes += Buffer.byteLength(chunk) })
  try {
    await pipeline(source, sftp.createWriteStream(tmp))
    await sftpPublishTemp(sftp, tmp, remotePath)
    return bytes
  } catch (err) {
    sftp.unlink(tmp, () => {})
    throw classifySftpError(err, remotePath)
  }
}

async function sftpGetAtomic(sftp: SFTPWrapper, remotePath: string, localPath: string): Promise<number> {
  const tmp = `${localPath}.codex-tmp-${randomUUID()}`
  const source = sftp.createReadStream(remotePath)
  let bytes = 0
  source.on('data', (chunk: string | Buffer) => { bytes += Buffer.byteLength(chunk) })
  try {
    await pipeline(source, createWriteStream(tmp))
    await localRename(tmp, localPath)
    return bytes
  } catch (err) {
    await localUnlink(tmp).catch(() => {})
    throw classifySftpError(err, remotePath)
  }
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
    request: { command: string; workdir?: string; shell?: string; login?: boolean; tty?: boolean },
  ): Promise<{ process: LiveRemoteProcess; notes: string[] }> {
    const { pooled, notes } = await this.acquire(connection)
    const { execCmd, stdinScript } = buildExecWrapper(connection, request.command, request.workdir, request.shell, request.login)
    if (stdinScript !== undefined && request.tty) {
      this.release(pooled)
      throw new RemoteError('TTY commands must be shorter than 64 KiB', 'REMOTE_TOO_LARGE')
    }
    let channel: ClientChannel
    try {
      channel = await new Promise<ClientChannel>((resolve, reject) => {
        pooled.client.exec(execCmd, { pty: request.tty ? { term: 'xterm-256color', cols: 120, rows: 40 } : false }, (err, ch) => {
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
      const m = new RegExp(`^${PGID_MARKER}(\\d+)\\r?$`).exec(firstLine)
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

    // Like exec_command, only tty=true keeps stdin open for write_stdin.
    if (stdinScript !== undefined) {
      channel.write(stdinScript)
    }
    if (!request.tty) channel.end()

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
        sendInput: (data: string) => {
          if (closing.isClosed()) throw new RemoteError('remote session has exited', 'REMOTE_IO_ERROR')
          if (!request.tty) throw new RemoteError('stdin is closed; start with tty: true to send input', 'REMOTE_IO_ERROR')
          channel.write(data)
        },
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

  /** Validate every hunk before publishing; each resulting file is written via SFTP rename. */
  async applyPatch(connection: RemoteConnection, patch: string): Promise<{ result: string; notes: string[] }> {
    if (Buffer.byteLength(patch) > this.opts.maxReadBytes) {
      throw new RemoteError('patch exceeds the text size limit', 'REMOTE_TOO_LARGE')
    }
    const operations = parsePatch(patch)
    // Resolve every path before connecting or making changes.
    for (const op of operations) {
      resolveRemotePath(connection.remoteRoot, op.path)
      if (op.kind === 'update' && op.moveTo) resolveRemotePath(connection.remoteRoot, op.moveTo)
    }
    const { pooled, notes } = await this.acquire(connection)
    try {
      const sftp = await sftpOf(pooled)
      const files = new Map<string, { content: string | undefined; mode?: number; dirty: boolean }>()
      const load = async (path: string) => {
        const absolute = resolveRemotePath(connection.remoteRoot, path)
        let file = files.get(absolute)
        if (!file) {
          const stats = await sftpStat(sftp, absolute)
          if (stats !== undefined && !stats.isFile()) {
            throw new RemoteError(`not a regular file: ${path}`, 'REMOTE_IO_ERROR')
          }
          file = {
            content: stats === undefined ? undefined : decodeUtf8Strict(await sftpReadAll(sftp, absolute, this.opts.maxReadBytes), path),
            mode: stats?.mode,
            dirty: false,
          }
          files.set(absolute, file)
        }
        return file
      }
      const summary: string[] = []
      for (const op of operations) {
        const source = await load(op.path)
        if (op.kind === 'add') {
          source.content = op.content
          source.dirty = true
          summary.push(`A ${op.path}`)
        } else {
          if (source.content === undefined) throw new RemoteError(`file not found: ${op.path}`, 'REMOTE_NOT_FOUND')
          if (op.kind === 'delete') {
            source.content = undefined
            source.dirty = true
            summary.push(`D ${op.path}`)
          } else {
            const updated = updateText(source.content, op)
            const destination = op.moveTo ? await load(op.moveTo) : source
            if (destination !== source) {
              destination.mode = source.mode
              source.content = undefined
              source.dirty = true
            }
            destination.content = updated
            destination.dirty = true
            summary.push(`M ${op.moveTo ?? op.path}`)
          }
        }
      }
      for (const file of files.values()) {
        if (file.content !== undefined && Buffer.byteLength(file.content) > this.opts.maxReadBytes) {
          throw new RemoteError('patched file exceeds the text size limit', 'REMOTE_TOO_LARGE')
        }
      }
      for (const [path, file] of files) {
        if (!file.dirty || file.content === undefined) continue
        await sftpMkdirP(sftp, posix.dirname(path))
        await sftpWriteAtomic(sftp, path, Buffer.from(file.content), file.mode)
      }
      for (const [path, file] of files) {
        if (!file.dirty || file.content !== undefined) continue
        await new Promise<void>((resolve, reject) => {
          sftp.unlink(path, (err) => err ? reject(classifySftpError(err, path)) : resolve())
        })
      }
      return { result: `Success. Updated the following files:\n${summary.join('\n')}`, notes }
    } finally {
      this.release(pooled)
    }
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
