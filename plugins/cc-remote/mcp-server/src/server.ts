/**
 * MCP server factory wiring all cc-remote tools, project root tracking,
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

/** Shown to the model at session start (Claude Code cuts this at 4096 characters). */
export const SERVER_INSTRUCTIONS = [
  'Remote SSH tools for the project server named in <projectRoot>/.dsh/config.yml (read on every call; no parent or child directory is searched).',
  'Use remote_bash, remote_read, remote_write and remote_edit for the remote machine, and the built-in Bash, Read, Write and Edit for local files. Paths are relative to remoteRoot and cannot leave it.',
  'remote_read, remote_write and remote_edit follow the same rules as Read, Write and Edit: read a file before changing it; remote_write overwrites and never appends; old_string must be unique unless replace_all is true.',
  'remote_push and remote_pull move one file over SFTP between the local project and remoteRoot; archive directories with tar through remote_bash first.',
  'Long jobs (GPU training, Slurm): start with run_in_background: true. Do not poll. Run the returned wait_command with Bash (run_in_background: true) and end your turn; Claude Code wakes you when it exits. For sbatch, submit first, then start a watcher such as: while squeue -j <id> -h 2>/dev/null | grep -q .; do sleep 30; done; sacct -j <id> --format=JobID,State,ExitCode -n.',
  'REMOTE_HOST_KEY_MISMATCH means the server presented a different key than the one recorded in .dsh/known_hosts.json. Stop and ask the user. Never delete or edit that file, and never put the new fingerprint in the config yourself.',
  'Only key and ssh-agent authentication are supported.',
].join('\n')

export interface CreateServerOptions {
  initialProjectRoot?: string
  lockProjectRoot?: boolean
  poolOptions?: SshPoolOptions
  waitScriptPath?: string
}

export interface CcRemoteRuntime {
  server: McpServer
  pool: SshPool
  tasks: TaskRegistry
  getProjectRoot: () => string
  dispose: () => Promise<void>
}

export function createCcRemoteRuntime(options: CreateServerOptions = {}): CcRemoteRuntime {
  let projectRoot = resolve(options.initialProjectRoot ?? process.cwd())
  const lockProjectRoot = options.lockProjectRoot ?? false
  const pool = new SshPool(options.poolOptions)
  const tasks = new TaskRegistry(pool)
  const waitScriptPath = options.waitScriptPath ?? fileURLToPath(new URL('./wait-task.ts', import.meta.url))

  const server = new McpServer(
    { name: 'cc-remote', version: '0.1.0' },
    {
      instructions: SERVER_INSTRUCTIONS,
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
