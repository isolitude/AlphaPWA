import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { SshPool } from './ssh-pool.ts'
import type { SshPoolOptions } from './ssh-pool.ts'
import { TaskRegistry } from './tasks.ts'
import { registerCommandTools } from './tools/command.ts'
import { registerFileTools } from './tools/files.ts'
import { registerTransferTools } from './tools/transfer.ts'
import type { ToolContext } from './tools/context.ts'

export const SERVER_INSTRUCTIONS = [
  'codex-remote provides SSH tools for the project bound at server startup. Each call reads exactly <project>/.dsh/config.yml; no parent/child search.',
  'Use remote_exec_command and remote_write_stdin like native exec_command and write_stdin, with remote paths and remote session IDs. Read/search using rg, sed, cat and other remote commands. Edit with remote_apply_patch using Codex patch syntax in its patch field. Native tools act locally.',
  'yield_time_ms is a wait budget, not a kill timeout. Only tty:true accepts stdin or Ctrl-C. For long jobs run the returned wait_command with local exec_command and wait on that LOCAL session with native write_stdin. Then collect remote output once with remote_write_stdin. Keep the turn active while waiting; do not assume completion wakes a finished turn.',
  'remote_push and remote_pull transfer single files between this project and remoteRoot. Session IDs and the local completion socket belong to this MCP process and do not survive restart. Use sbatch or nohup with logs for jobs that must survive a disconnect.',
  'On REMOTE_HOST_KEY_MISMATCH, report the changed key and ask the user whether rotation was intentional. Do not delete/edit known_hosts.json or replace the configured fingerprint to bypass the error.',
].join('\n')

export interface CreateServerOptions {
  projectRoot?: string
  poolOptions?: SshPoolOptions
}

export function createCodexRemoteRuntime(options: CreateServerOptions = {}) {
  const projectRoot = resolve(options.projectRoot ?? process.cwd())
  const pool = new SshPool(options.poolOptions)
  const tasks = new TaskRegistry(pool)
  const server = new McpServer({ name: 'codex-remote', version: '0.1.0' }, { instructions: SERVER_INSTRUCTIONS })
  const ctx: ToolContext = {
    getProjectRoot: () => projectRoot, pool, tasks,
    waitScriptPath: fileURLToPath(new URL('./wait-task.ts', import.meta.url)),
  }
  registerCommandTools(server, ctx)
  registerFileTools(server, ctx)
  registerTransferTools(server, ctx)
  return {
    server, pool, tasks, getProjectRoot: () => projectRoot,
    dispose: async () => {
      tasks.dispose()
      pool.dispose()
      await server.close()
    },
  }
}
