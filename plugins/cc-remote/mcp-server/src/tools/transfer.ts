/**
 * `remote_push` and `remote_pull` — atomic SFTP single-file transfers between
 * `<projectRoot>` and `<remoteRoot>`.
 */

import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { z } from 'zod'
import { resolveLocalPath } from '../errors.ts'
import { errorResult, loadConnectionForCall, withNotes } from './context.ts'
import type { ToolContext } from './context.ts'

export function registerTransferTools(server: McpServer, ctx: ToolContext): void {
  server.registerTool(
    'remote_push',
    {
      description:
        'Upload one local file from the project workspace to the remote server over SFTP atomically. ' +
        'Refuses to overwrite an existing remote file unless overwrite is true; creates remote parent directories automatically.',
      inputSchema: {
        local_path: z.string().min(1).describe('Local source file path (relative to project root, or absolute inside project root).'),
        remote_path: z.string().min(1).describe('Remote destination file path (relative to remoteRoot, or absolute within remoteRoot).'),
        overwrite: z.boolean().optional().describe('Replace an existing remote file (defaults to false).'),
      },
      _meta: { 'anthropic/alwaysLoad': true },
    },
    async (args) => {
      try {
        const connection = await loadConnectionForCall(ctx)
        const localAbs = resolveLocalPath(connection.projectRoot, args.local_path)
        const { result, notes } = await ctx.pool.pushFile(connection, {
          localPath: localAbs,
          remotePath: args.remote_path,
          overwrite: args.overwrite,
        })
        return {
          content: [{ type: 'text', text: withNotes(`Uploaded ${result.bytes} bytes from ${args.local_path} to ${result.remotePath}`, notes) }],
        }
      } catch (err) {
        return errorResult(err)
      }
    },
  )

  server.registerTool(
    'remote_pull',
    {
      description:
        'Download one remote file to the local project workspace over SFTP atomically. ' +
        'Refuses to overwrite an existing local file unless overwrite is true; creates local parent directories automatically.',
      inputSchema: {
        remote_path: z.string().min(1).describe('Remote source file path (relative to remoteRoot, or absolute within remoteRoot).'),
        local_path: z.string().min(1).describe('Local destination file path (relative to project root, or absolute inside project root).'),
        overwrite: z.boolean().optional().describe('Replace an existing local file (defaults to false).'),
      },
      _meta: { 'anthropic/alwaysLoad': true },
    },
    async (args) => {
      try {
        const connection = await loadConnectionForCall(ctx)
        const localAbs = resolveLocalPath(connection.projectRoot, args.local_path)
        const { result, notes } = await ctx.pool.pullFile(connection, {
          remotePath: args.remote_path,
          localPath: localAbs,
          overwrite: args.overwrite,
        })
        return {
          content: [{ type: 'text', text: withNotes(`Downloaded ${result.bytes} bytes from ${result.remotePath} to ${args.local_path}`, notes) }],
        }
      } catch (err) {
        return errorResult(err)
      }
    },
  )
}
