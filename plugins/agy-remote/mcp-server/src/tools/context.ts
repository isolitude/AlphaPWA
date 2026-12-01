/**
 * Shared runtime context and error formatting for agy-remote MCP tools.
 */

import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { loadRemoteConnection } from '../config.ts'
import type { RemoteConnection } from '../config.ts'
import { RemoteError, messageOf } from '../errors.ts'
import { consumeHookProjectRoot } from '../hook-context.ts'
import type { SshPool } from '../ssh-pool.ts'
import type { TaskRegistry } from '../tasks.ts'

export interface ToolContext {
  getProjectRoot: () => string
  pool: SshPool
  tasks: TaskRegistry
  waitScriptPath: string
  hookContextDir?: string
}

export async function loadConnectionForCall(
  ctx: ToolContext,
  toolName?: string,
  args?: unknown,
): Promise<RemoteConnection> {
  const hookedRoot =
    toolName !== undefined
      ? consumeHookProjectRoot({ toolName, args, contextDir: ctx.hookContextDir })
      : undefined
  return loadRemoteConnection(hookedRoot ?? ctx.getProjectRoot())
}

export function withNotes(text: string, notes: readonly string[]): string {
  if (notes.length === 0) return text
  return `${notes.map((n) => `[agy-remote] ${n}`).join('\n')}\n\n${text}`
}

export function errorResult(err: unknown): { isError: true; content: Array<{ type: 'text'; text: string }> } {
  const prefix = err instanceof RemoteError ? `Error [${err.code}]: ` : 'Error: '
  return {
    isError: true,
    content: [{ type: 'text', text: `${prefix}${messageOf(err)}` }],
  }
}

export type ToolRegistrar = (server: McpServer, ctx: ToolContext) => void
