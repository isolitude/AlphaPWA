import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js'
import { createCodexRemoteRuntime } from './server.ts'

function projectDir(argv: string[]): string | undefined {
  const at = argv.indexOf('--project-dir')
  if (at >= 0) {
    const value = argv[at + 1]
    if (!value || value.startsWith('--')) throw new Error('--project-dir requires a directory')
    return value
  }
  return process.env['CODEX_REMOTE_PROJECT_DIR'] || undefined
}

async function main(): Promise<void> {
  const runtime = createCodexRemoteRuntime({ projectRoot: projectDir(process.argv.slice(2)) })
  await runtime.tasks.startWaitServer()
  await runtime.server.connect(new StdioServerTransport())
  let shuttingDown = false
  const shutdown = () => {
    if (shuttingDown) return
    shuttingDown = true
    void runtime.dispose().finally(() => { process.exit(0) })
  }
  process.on('SIGINT', shutdown)
  process.on('SIGTERM', shutdown)
  process.stdin.on('close', shutdown)
}
main().catch((err: unknown) => { console.error('codex-remote fatal error:', err); process.exit(1) })
