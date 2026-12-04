/** Local exec_command completion bridge; it never consumes remote output. */
import { createConnection } from 'node:net'

const args = process.argv.slice(2)
const sock = args[args.indexOf('--sock') + 1]
const session = Number(args[args.indexOf('--session') + 1])
if (!args.includes('--sock') || !sock || !args.includes('--session') || !Number.isInteger(session) || session <= 0) {
  console.error('Usage: node wait-task.ts --sock <socket> --session <remote-session-id>')
  process.exit(2)
}
const client = createConnection(sock)
let raw = ''
let handled = false
client.on('connect', () => { client.write(`${JSON.stringify({ op: 'wait', session_id: session })}\n`) })
client.on('data', (chunk) => {
  raw += chunk.toString('utf8')
  if (!raw.includes('\n')) return
  try {
    const result = JSON.parse(raw.slice(0, raw.indexOf('\n'))) as { error?: string }
    handled = true
    console.log(JSON.stringify(result))
    client.destroy()
    // Bridge success is separate from the remote exit_code in the JSON.
    process.exitCode = result.error ? 1 : 0
  } catch {
    console.error('Invalid response from codex-remote wait socket')
    handled = true
    process.exitCode = 1
    client.destroy()
  }
})
client.on('error', (err) => {
  handled = true
  console.error(`codex-remote wait failed: ${err.message}`)
  process.exitCode = 1
})
client.on('close', () => {
  if (!handled) {
    console.error('codex-remote wait socket closed before completion; inspect the remote job after reconnecting')
    process.exitCode = 1
  }
})
for (const signal of ['SIGINT', 'SIGTERM'] as const) {
  process.on(signal, () => { handled = true; client.destroy(); process.exitCode = 130 })
}
