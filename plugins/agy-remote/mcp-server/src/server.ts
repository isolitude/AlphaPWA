/**
 * MCP server factory wiring all agy-remote tools, project root tracking,
 * SSH connection pooling, and background task management.
 */

import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { RootsListChangedNotificationSchema } from '@modelcontextprotocol/sdk/types.js'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { SshPool } from './ssh-pool.ts'
import type { SshPoolOptions } from './ssh-pool.ts'
import { TaskRegistry } from './tasks.ts'
import { registerCommandTools } from './tools/command.ts'
import type { ToolContext } from './tools/context.ts'
import { registerFileTools } from './tools/files.ts'
import { registerTransferTools } from './tools/transfer.ts'

export interface CreateServerOptions {
  initialProjectRoot?: string
  lockProjectRoot?: boolean
  poolOptions?: SshPoolOptions
  waitScriptPath?: string
  hookContextDir?: string
}

export interface AgyRemoteRuntime {
  server: McpServer
  pool: SshPool
  tasks: TaskRegistry
  getProjectRoot: () => string
  dispose: () => Promise<void>
}

export function createAgyRemoteRuntime(options: CreateServerOptions = {}): AgyRemoteRuntime {
  let projectRoot = resolve(options.initialProjectRoot ?? process.cwd())
  const lockProjectRoot = options.lockProjectRoot ?? false
  const pool = new SshPool(options.poolOptions)
  const tasks = new TaskRegistry(pool)
  const waitScriptPath = options.waitScriptPath ?? fileURLToPath(new URL('./wait-task.ts', import.meta.url))

  const server = new McpServer(
    { name: 'agy-remote', version: '0.1.0' },
    {
      instructions:
        'Project-bound remote SSH tools reading <projectRoot>/.dsh/config.yml live on each call. ' +
        'For long-running GPU commands, invoke local run_command with the wait_command returned by remote_run_command.',
    },
  )

  const refreshProjectRootFromClient = async (): Promise<void> => {
    if (lockProjectRoot) return
    const caps = server.server.getClientCapabilities()
    if (!caps?.roots) return
    try {
      const res = await server.server.listRoots()
      const fileRoot = res.roots.find((r) => r.uri.startsWith('file://'))
      if (fileRoot !== undefined) {
        projectRoot = resolve(fileURLToPath(fileRoot.uri))
      }
    } catch {
      /* retain fallback cwd if client does not answer roots/list */
    }
  }

  server.server.oninitialized = () => {
    void refreshProjectRootFromClient()
  }

  server.server.setNotificationHandler(RootsListChangedNotificationSchema, async () => {
    await refreshProjectRootFromClient()
  })

  const ctx: ToolContext = {
    getProjectRoot: () => projectRoot,
    pool,
    tasks,
    waitScriptPath,
    hookContextDir: options.hookContextDir,
  }

  registerCommandTools(server, ctx)
  registerFileTools(server, ctx)
  registerTransferTools(server, ctx)

  const dispose = async (): Promise<void> => {
    tasks.dispose()
    pool.dispose()
    try {
      await server.close()
    } catch {
      /* ignore close errors during shutdown */
    }
  }

  return {
    server,
    pool,
    tasks,
    getProjectRoot: () => projectRoot,
    dispose,
  }
}
