/**
 * Remote task registry + UNIX domain socket wait bridge for zero-polling
 * reactive wakeup via agy's native `run_command`.
 */

import { randomUUID } from 'node:crypto'
import { chmodSync, unlinkSync } from 'node:fs'
import { createServer } from 'node:net'
import type { Server, Socket } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { RemoteError } from './errors.ts'
import type { LiveRemoteProcess, RemoteRunResult, SshPool } from './ssh-pool.ts'
import type { RemoteConnection } from './config.ts'

export type TaskStatus = 'running' | 'completed' | 'failed' | 'killed'

export interface TaskCompletionPayload {
  taskId: string
  status: Exclude<TaskStatus, 'running'>
  exitCode: number | null
  signal: string | null
  timedOut: boolean
  stdoutTail: string
  stderrTail: string
  error?: string
}

interface ManagedTask {
  readonly id: string
  readonly command: string
  readonly workdir: string
  readonly hostLabel: string
  readonly startedAt: string
  finishedAt?: string
  status: TaskStatus
  exitCode: number | null
  signal: string | null
  timedOut: boolean
  error?: string
  readonly process: LiveRemoteProcess
  stdoutCursor: number
  stderrCursor: number
  readonly waiters: Set<(payload: TaskCompletionPayload) => void>
}

export class TaskRegistry {
  private readonly tasks = new Map<string, ManagedTask>()
  private readonly pool: SshPool
  private server: Server | undefined
  private sockPath: string | undefined
  private seq = 0

  constructor(pool: SshPool) {
    this.pool = pool
  }

  get socketPath(): string | undefined {
    return this.sockPath
  }

  async startWaitServer(customSocketPath?: string): Promise<string> {
    if (this.sockPath !== undefined) return this.sockPath
    const sockPath = customSocketPath ?? join(tmpdir(), `agy-remote-${process.pid}-${randomUUID().slice(0, 8)}.sock`)
    try {
      unlinkSync(sockPath)
    } catch {
      /* ignore if absent */
    }

    const server = createServer((socket) => {
      this.handleWaitClient(socket)
    })

    await new Promise<void>((resolve, reject) => {
      server.once('error', reject)
      server.listen(sockPath, () => {
        server.removeListener('error', reject)
        resolve()
      })
    })
    try {
      chmodSync(sockPath, 0o600)
    } catch {
      /* best effort */
    }
    this.server = server
    this.sockPath = sockPath
    return sockPath
  }

  private handleWaitClient(socket: Socket): void {
    let buffer = ''
    let activeCleanup: (() => void) | undefined

    socket.on('close', () => {
      activeCleanup?.()
    })
    socket.on('error', () => {
      activeCleanup?.()
    })

    socket.on('data', (chunk) => {
      buffer += chunk.toString('utf8')
      const nl = buffer.indexOf('\n')
      if (nl === -1) return
      const line = buffer.slice(0, nl).trim()
      buffer = buffer.slice(nl + 1)

      let req: unknown
      try {
        req = JSON.parse(line)
      } catch {
        socket.end(`${JSON.stringify({ error: 'invalid JSON request' })}\n`)
        return
      }
      if (typeof req !== 'object' || req === null || (req as Record<string, unknown>)['op'] !== 'wait') {
        socket.end(`${JSON.stringify({ error: 'unsupported operation' })}\n`)
        return
      }
      const taskId = (req as Record<string, unknown>)['taskId']
      if (typeof taskId !== 'string') {
        socket.end(`${JSON.stringify({ error: 'taskId must be a string' })}\n`)
        return
      }

      const task = this.tasks.get(taskId)
      if (task === undefined) {
        socket.end(`${JSON.stringify({ error: `task '${taskId}' not found` })}\n`)
        return
      }

      const sendAndClose = (payload: TaskCompletionPayload): void => {
        if (!socket.destroyed) {
          socket.end(`${JSON.stringify(payload)}\n`)
        }
      }

      if (task.status !== 'running') {
        sendAndClose(this.completionPayload(task))
        return
      }

      const listener = (payload: TaskCompletionPayload): void => {
        activeCleanup = undefined
        sendAndClose(payload)
      }
      task.waiters.add(listener)
      activeCleanup = () => {
        task.waiters.delete(listener)
      }
    })
  }

  private completionPayload(task: ManagedTask): TaskCompletionPayload {
    return {
      taskId: task.id,
      status: task.status === 'running' ? 'completed' : task.status,
      exitCode: task.exitCode,
      signal: task.signal,
      timedOut: task.timedOut,
      stdoutTail: task.process.stdout.tailText(),
      stderrTail: task.process.stderr.tailText(),
      ...(task.error !== undefined ? { error: task.error } : {}),
    }
  }

  async runCommand(
    connection: RemoteConnection,
    request: {
      command: string
      workdir?: string
      waitMsBeforeAsync?: number
      isDaemon?: boolean
      timeoutMs?: number
    },
  ): Promise<
    | {
        mode: 'completed'
        result: RemoteRunResult
        notes: string[]
      }
    | {
        mode: 'background'
        taskId: string
        stdoutPreview: string
        stderrPreview: string
        notes: string[]
      }
  > {
    this.seq += 1
    const taskId = `rt_${this.seq}_${randomUUID().slice(0, 6)}`
    const { process: proc, notes } = await this.pool.startCommand(connection, {
      command: request.command,
      workdir: request.workdir,
      timeoutMs: request.timeoutMs,
    })

    const task: ManagedTask = {
      id: taskId,
      command: request.command,
      workdir: request.workdir ?? connection.remoteRoot,
      hostLabel: `${connection.user}@${connection.host}:${connection.port}`,
      startedAt: new Date().toISOString(),
      status: 'running',
      exitCode: null,
      signal: null,
      timedOut: false,
      process: proc,
      stdoutCursor: 0,
      stderrCursor: 0,
      waiters: new Set(),
    }
    this.tasks.set(taskId, task)

    const settledPromise = proc.done.then(
      (res) => {
        task.finishedAt = new Date().toISOString()
        task.exitCode = res.exitCode
        task.signal = res.signal
        task.timedOut = res.timedOut
        if (task.status === 'running') {
          task.status = res.signal !== null ? 'killed' : 'completed'
        }
        const payload = this.completionPayload(task)
        for (const notify of task.waiters) notify(payload)
        task.waiters.clear()
        return res
      },
      (err: unknown) => {
        task.finishedAt = new Date().toISOString()
        task.status = 'failed'
        task.error = err instanceof Error ? err.message : String(err)
        const payload = this.completionPayload(task)
        for (const notify of task.waiters) notify(payload)
        task.waiters.clear()
        throw err
      },
    )

    if (request.isDaemon === true) {
      // Prevent unhandled rejection if daemon errors asynchronously
      void settledPromise.catch(() => {})
      return {
        mode: 'background',
        taskId,
        stdoutPreview: '',
        stderrPreview: '',
        notes,
      }
    }

    const waitMs = request.waitMsBeforeAsync ?? 5_000
    let timer: NodeJS.Timeout | undefined
    const outcome = await Promise.race([
      settledPromise.then((res) => ({ kind: 'done' as const, res })),
      new Promise<{ kind: 'timeout' }>((resolve) => {
        timer = setTimeout(() => { resolve({ kind: 'timeout' }) }, waitMs)
        timer.unref()
      }),
    ])
    if (timer !== undefined) clearTimeout(timer)

    if (outcome.kind === 'done') {
      // Finished synchronously within waitMsBeforeAsync; remove from active background list
      this.tasks.delete(taskId)
      return {
        mode: 'completed',
        result: outcome.res,
        notes,
      }
    }

    void settledPromise.catch(() => {})
    const outSlice = proc.stdout.readFrom(0)
    const errSlice = proc.stderr.readFrom(0)
    task.stdoutCursor = outSlice.nextOffset
    task.stderrCursor = errSlice.nextOffset
    return {
      mode: 'background',
      taskId,
      stdoutPreview: outSlice.text,
      stderrPreview: errSlice.text,
      notes,
    }
  }

  listTasks(): Array<{
    taskId: string
    status: TaskStatus
    command: string
    workdir: string
    host: string
    startedAt: string
    finishedAt?: string
    exitCode: number | null
    signal: string | null
  }> {
    return Array.from(this.tasks.values()).map((t) => ({
      taskId: t.id,
      status: t.status,
      command: t.command,
      workdir: t.workdir,
      host: t.hostLabel,
      startedAt: t.startedAt,
      ...(t.finishedAt !== undefined ? { finishedAt: t.finishedAt } : {}),
      exitCode: t.exitCode,
      signal: t.signal,
    }))
  }

  getTaskStatus(taskId: string): {
    taskId: string
    status: TaskStatus
    command: string
    workdir: string
    host: string
    startedAt: string
    finishedAt?: string
    exitCode: number | null
    signal: string | null
    timedOut: boolean
    error?: string
    stdoutDelta: string
    stderrDelta: string
    stdoutLossy: boolean
    stderrLossy: boolean
  } {
    const task = this.requireTask(taskId)
    const out = task.process.stdout.readFrom(task.stdoutCursor)
    const err = task.process.stderr.readFrom(task.stderrCursor)
    task.stdoutCursor = out.nextOffset
    task.stderrCursor = err.nextOffset
    return {
      taskId: task.id,
      status: task.status,
      command: task.command,
      workdir: task.workdir,
      host: task.hostLabel,
      startedAt: task.startedAt,
      ...(task.finishedAt !== undefined ? { finishedAt: task.finishedAt } : {}),
      exitCode: task.exitCode,
      signal: task.signal,
      timedOut: task.timedOut,
      ...(task.error !== undefined ? { error: task.error } : {}),
      stdoutDelta: out.text,
      stderrDelta: err.text,
      stdoutLossy: out.lossy,
      stderrLossy: err.lossy,
    }
  }

  sendInput(taskId: string, input: string): void {
    const task = this.requireTask(taskId)
    if (task.status !== 'running') {
      throw new RemoteError(`cannot send input to task '${taskId}' (status: ${task.status})`, 'REMOTE_IO_ERROR')
    }
    task.process.sendInput(input)
  }

  killTask(taskId: string): { taskId: string; status: TaskStatus } {
    const task = this.requireTask(taskId)
    if (task.status === 'running') {
      task.status = 'killed'
      task.process.kill()
    }
    return { taskId: task.id, status: task.status }
  }

  private requireTask(taskId: string): ManagedTask {
    const task = this.tasks.get(taskId)
    if (task === undefined) {
      throw new RemoteError(`remote task '${taskId}' not found`, 'TASK_NOT_FOUND')
    }
    return task
  }

  dispose(): void {
    for (const task of this.tasks.values()) {
      if (task.status === 'running') {
        task.status = 'killed'
        task.process.kill()
      }
      task.waiters.clear()
    }
    this.tasks.clear()
    if (this.server !== undefined) {
      this.server.close()
      this.server = undefined
    }
    if (this.sockPath !== undefined) {
      try {
        unlinkSync(this.sockPath)
      } catch {
        /* ignore */
      }
      this.sockPath = undefined
    }
  }
}
