/**
 * Local wait-bridge CLI executed via agy's native `run_command`.
 * Connects to the agy-remote MCP server UNIX socket and blocks silently
 * (zero CPU, zero AI polling) until the remote task finishes, then prints
 * the result and exits so agy reactively wakes up the agent.
 */

import { createConnection } from 'node:net'

interface WaitResponse {
  taskId?: string
  status?: string
  exitCode?: number | null
  signal?: string | null
  timedOut?: boolean
  stdoutTail?: string
  stderrTail?: string
  error?: string
}

function parseArgs(argv: string[]): { sock: string; task: string } {
  let sock = ''
  let task = ''
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--sock' && i + 1 < argv.length) {
      sock = argv[i + 1]!
      i += 1
    } else if (argv[i] === '--task' && i + 1 < argv.length) {
      task = argv[i + 1]!
      i += 1
    }
  }
  if (!sock || !task) {
    console.error('Usage: node wait-task.ts --sock <unix-socket> --task <task-id>')
    process.exit(2)
  }
  return { sock, task }
}

const { sock, task } = parseArgs(process.argv.slice(2))

const client = createConnection(sock)
let raw = ''
let handled = false

function finishWithPayload(payload: WaitResponse): void {
  if (handled) return
  handled = true
  if (payload.error) {
    console.error(`Error waiting for remote task '${task}': ${payload.error}`)
    process.exit(1)
  }
  const lines: string[] = [
    `Remote task '${payload.taskId ?? task}' finished (status: ${payload.status ?? 'unknown'}, exit_code: ${payload.exitCode ?? 'null'}${payload.signal ? `, signal: ${payload.signal}` : ''}${payload.timedOut ? ', timed_out: true' : ''}).`,
  ]
  if (payload.stdoutTail) {
    lines.push('[stdout tail]')
    lines.push(payload.stdoutTail.replace(/\n$/, ''))
  }
  if (payload.stderrTail) {
    lines.push('[stderr tail]')
    lines.push(payload.stderrTail.replace(/\n$/, ''))
  }
  console.log(lines.join('\n'))
  const exit = payload.status === 'completed' && (payload.exitCode === 0 || payload.exitCode === null) ? 0 : (payload.exitCode ?? 1)
  process.exit(exit)
}

client.on('connect', () => {
  client.write(`${JSON.stringify({ op: 'wait', taskId: task })}\n`)
})

client.on('data', (chunk) => {
  raw += chunk.toString('utf8')
  const nl = raw.indexOf('\n')
  if (nl !== -1) {
    const line = raw.slice(0, nl).trim()
    try {
      finishWithPayload(JSON.parse(line) as WaitResponse)
    } catch {
      console.error(`Invalid JSON response from agy-remote wait server: ${line}`)
      process.exit(1)
    }
  }
})

client.on('close', () => {
  if (!handled) {
    console.error(`Wait socket closed unexpectedly before remote task '${task}' completed (MCP server may have exited; inspect remote status with remote_manage_task or remote_run_command).`)
    process.exit(1)
  }
})

client.on('error', (err) => {
  if (!handled) {
    console.error(`Failed to connect to agy-remote wait socket '${sock}': ${err.message}`)
    process.exit(1)
  }
})

for (const sig of ['SIGINT', 'SIGTERM'] as const) {
  process.on(sig, () => {
    client.destroy()
    process.exit(130)
  })
}
