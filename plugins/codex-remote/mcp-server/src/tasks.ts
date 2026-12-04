/** SSH sessions with exec_command/write_stdin yielding and a local completion bridge. */
import { randomInt, randomUUID } from 'node:crypto'
import { chmodSync, unlinkSync } from 'node:fs'
import { createServer } from 'node:net'
import type { Server } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { RemoteError } from './errors.ts'
import type { RemoteConnection } from './config.ts'
import type { LiveRemoteProcess, RemoteRunResult, SshPool } from './ssh-pool.ts'

interface Session {
  process: LiveRemoteProcess
  done: Promise<void>
  result?: RemoteRunResult
  error?: string
  stdoutCursor: number
  stderrCursor: number
  busy: boolean
  listeners: Set<() => void>
}

export interface ExecResult {
  chunk_id: string
  wall_time_seconds: number
  output: string
  session_id?: number
  exit_code?: number | null
  original_token_count?: number
}

export class TaskRegistry {
  private readonly sessions = new Map<number, Session>()
  private nextId = randomInt(10000, 1000000)
  private server?: Server
  socketPath?: string

  private readonly pool: SshPool

  constructor(pool: SshPool) { this.pool = pool }

  async exec(connection: RemoteConnection, request: {
    cmd: string; workdir?: string; shell?: string; login?: boolean; tty?: boolean
    yield_time_ms?: number; max_output_tokens?: number
  }): Promise<{ result: ExecResult; notes: string[] }> {
    const started = Date.now()
    const { process, notes } = await this.pool.startCommand(connection, {
      command: request.cmd, workdir: request.workdir, shell: request.shell,
      login: request.login, tty: request.tty,
    })
    const id = this.nextId++
    const session: Session = {
      process, done: Promise.resolve(), stdoutCursor: 0, stderrCursor: 0,
      busy: false, listeners: new Set(),
    }
    session.done = process.done.then(
      (result) => { session.result = result },
      (err: unknown) => { session.error = err instanceof Error ? err.message : String(err) },
    ).then(() => {
      for (const listener of session.listeners) listener()
      session.listeners.clear()
    })
    this.sessions.set(id, session)
    await this.wait(session, request.yield_time_ms ?? 10000)
    return { result: this.collect(id, session, started, request.max_output_tokens), notes }
  }

  async writeStdin(request: {
    session_id: number; chars?: string; yield_time_ms?: number; max_output_tokens?: number
  }): Promise<ExecResult> {
    const started = Date.now()
    const session = this.requireSession(request.session_id)
    if (session.busy) throw new RemoteError('another write_stdin call is already waiting on this session', 'REMOTE_IO_ERROR')
    session.busy = true
    try {
      if (request.chars) session.process.sendInput(request.chars)
      await this.wait(session, request.yield_time_ms ?? (request.chars ? 250 : 5000))
      return this.collect(request.session_id, session, started, request.max_output_tokens)
    } finally {
      session.busy = false
    }
  }

  private async wait(session: Session, ms: number): Promise<void> {
    let timer: NodeJS.Timeout | undefined
    try {
      await Promise.race([
        session.done,
        new Promise<void>((resolve) => { timer = setTimeout(resolve, ms) }),
      ])
    } finally {
      if (timer !== undefined) clearTimeout(timer)
    }
  }

  private collect(id: number, session: Session, started: number, maxTokens = 10000): ExecResult {
    const stdout = session.process.stdout.readFrom(session.stdoutCursor)
    const stderr = session.process.stderr.readFrom(session.stderrCursor)
    session.stdoutCursor = stdout.nextOffset
    session.stderrCursor = stderr.nextOffset
    let output = (stdout.lossy || stderr.lossy ? '[earlier output dropped by buffer limit]\n' : '') + stdout.text
    if (stderr.text) output += `${output && !output.endsWith('\n') ? '\n' : ''}[stderr]\n${stderr.text}`
    if (session.error) output += `\n[SSH session error: ${session.error}]`
    const originalTokens = Math.ceil(output.length / 4)
    const maxChars = maxTokens * 4
    if (output.length > maxChars) {
      const head = Math.ceil(maxChars / 2)
      const tail = Math.floor(maxChars / 2)
      output = `${output.slice(0, head)}\n[output truncated]\n${tail ? output.slice(-tail) : ''}`
    }
    const finished = session.result !== undefined || session.error !== undefined
    if (finished) this.sessions.delete(id)
    return {
      chunk_id: randomUUID().slice(0, 8), wall_time_seconds: (Date.now() - started) / 1000,
      output, ...(originalTokens > maxTokens ? { original_token_count: originalTokens } : {}),
      ...(finished ? { exit_code: session.result?.exitCode ?? null } : { session_id: id }),
    }
  }

  private requireSession(id: number): Session {
    const session = this.sessions.get(id)
    if (!session) throw new RemoteError(`remote session '${id}' not found (it exited, or the MCP server restarted)`, 'TASK_NOT_FOUND')
    return session
  }

  async startWaitServer(): Promise<string> {
    if (this.socketPath) return this.socketPath
    const path = join(tmpdir(), `codex-remote-${process.pid}-${randomUUID().slice(0, 8)}.sock`)
    const server = createServer((socket) => {
      let buffer = ''
      let cleanup: (() => void) | undefined
      let requested = false
      socket.on('error', () => { cleanup?.() })
      socket.on('close', () => { cleanup?.() })
      socket.on('data', (chunk) => {
        if (requested) return
        buffer += chunk.toString('utf8')
        if (buffer.length > 4096) { socket.destroy(); return }
        if (!buffer.includes('\n')) return
        requested = true
        try {
          const req = JSON.parse(buffer.slice(0, buffer.indexOf('\n'))) as { op?: string; session_id?: number }
          if (req.op !== 'wait' || !Number.isInteger(req.session_id)) throw new Error('expected wait and numeric session_id')
          const id = req.session_id!
          const session = this.requireSession(id)
          const send = () => {
            if (!socket.destroyed) socket.end(`${JSON.stringify({
              session_id: id, exit_code: session.result?.exitCode ?? null,
              signal: session.result?.signal ?? null, error: session.error,
            })}\n`)
          }
          if (session.result || session.error) send()
          else {
            session.listeners.add(send)
            cleanup = () => { session.listeners.delete(send) }
          }
        } catch (err: unknown) {
          socket.end(`${JSON.stringify({ error: err instanceof Error ? err.message : String(err) })}\n`)
        }
      })
    })
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject)
      server.listen(path, () => { server.removeListener('error', reject); resolve() })
    })
    chmodSync(path, 0o600)
    this.server = server
    this.socketPath = path
    return path
  }

  dispose(): void {
    for (const session of this.sessions.values()) {
      if (!session.result && !session.error) session.process.kill()
      session.error = 'MCP server shutting down'
      for (const listener of session.listeners) listener()
      session.listeners.clear()
    }
    this.sessions.clear()
    this.server?.close()
    if (this.socketPath) {
      try { unlinkSync(this.socketPath) } catch { /* already removed */ }
    }
    this.server = undefined
    this.socketPath = undefined
  }
}
