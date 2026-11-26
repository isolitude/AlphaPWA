/**
 * Stdio entrypoint for the agy-remote MCP server.
 */

import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js'
import { createAgyRemoteRuntime } from './server.ts'

function parseProjectDirArg(argv: string[]): string | undefined {
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--project-dir' && i + 1 < argv.length) {
      return argv[i + 1]
    }
  }
  return process.env['AGY_PROJECT_DIR'] || undefined
}

async function main(): Promise<void> {
  const explicitProjectDir = parseProjectDirArg(process.argv.slice(2))
  const runtime = createAgyRemoteRuntime({
    initialProjectRoot: explicitProjectDir ?? process.cwd(),
    lockProjectRoot: explicitProjectDir !== undefined,
  })

  await runtime.tasks.startWaitServer()

  const transport = new StdioServerTransport()
  await runtime.server.connect(transport)

  let shuttingDown = false
  const shutdown = (): void => {
    if (shuttingDown) return
    shuttingDown = true
    void runtime.dispose().finally(() => {
      process.exit(0)
    })
  }

  process.on('SIGINT', shutdown)
  process.on('SIGTERM', shutdown)
  process.stdin.on('close', shutdown)
}

main().catch((err: unknown) => {
  console.error('agy-remote fatal error:', err)
  process.exit(1)
})
