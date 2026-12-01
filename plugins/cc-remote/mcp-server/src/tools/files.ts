/**
 * `remote_read`, `remote_write`, `remote_edit`: the remote counterparts of
 * Claude Code's Read, Write and Edit tools, with the same parameter names.
 */

import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { z } from 'zod'
import { READ_MAX_BYTES_PER_CALL, READ_MAX_LINES_PER_CALL } from '../ssh-pool.ts'
import { errorResult, loadConnectionForCall, withNotes } from './context.ts'
import type { ToolContext } from './context.ts'

const ALWAYS_LOAD = { 'anthropic/alwaysLoad': true }

export function registerFileTools(server: McpServer, ctx: ToolContext): void {
  server.registerTool(
    'remote_read',
    {
      description:
        `Read a UTF-8 text file on the remote server, with line numbers. Same contract as the Read tool: ` +
        `offset is the 1-based first line, limit is the number of lines. One call returns at most ` +
        `${READ_MAX_LINES_PER_CALL} lines or ${READ_MAX_BYTES_PER_CALL} bytes. Relative paths resolve against remoteRoot. ` +
        `Read a file before remote_write or remote_edit changes it.`,
      inputSchema: {
        file_path: z.string().min(1).describe('Path on the remote server (relative to remoteRoot, or absolute within it).'),
        offset: z.number().int().min(1).optional().describe('Line number to start reading from (1-based).'),
        limit: z.number().int().min(1).optional().describe('Number of lines to read.'),
      },
      _meta: ALWAYS_LOAD,
    },
    async (args) => {
      try {
        const connection = await loadConnectionForCall(ctx)
        const { result, notes } = await ctx.pool.readTextWindow(connection, {
          path: args.file_path,
          offset: args.offset,
          limit: args.limit,
        })

        let body: string
        if (result.totalLines === 0) {
          body = '(The file exists but its contents are empty.)'
        } else if (result.startLine > result.totalLines) {
          body = `(The file has ${result.totalLines} lines; offset ${result.startLine} is past the end.)`
        } else {
          body = result.text
          if (result.lineTruncated) {
            body += `\n(PARTIAL view: line ${result.startLine} is longer than ${READ_MAX_BYTES_PER_CALL} bytes and was cut. Use remote_bash with cut or head -c to see more of it.)`
          } else if (result.capped) {
            body += `\n(PARTIAL view: lines ${result.startLine}-${result.endLine} of ${result.totalLines}. Call again with offset: ${result.endLine + 1} to continue.)`
          }
        }
        return { content: [{ type: 'text', text: withNotes(body, notes) }] }
      } catch (err) {
        return errorResult(err)
      }
    },
  )

  server.registerTool(
    'remote_write',
    {
      description:
        'Create a file on the remote server, or overwrite one with the full content given. Same contract as the Write tool: ' +
        'it never appends, and overwriting an existing file requires remote_read on it first (this session, unchanged since). ' +
        'Parent directories are created. For partial changes use remote_edit.',
      inputSchema: {
        file_path: z.string().min(1).describe('Path on the remote server (relative to remoteRoot, or absolute within it).'),
        content: z.string().describe('The full content to write.'),
      },
      _meta: ALWAYS_LOAD,
    },
    async (args) => {
      try {
        const connection = await loadConnectionForCall(ctx)
        const { result, notes } = await ctx.pool.writeText(connection, { path: args.file_path, content: args.content })
        const msg = result.created ? `Created file ${result.path}` : `Overwrote file ${result.path}`
        return { content: [{ type: 'text', text: withNotes(msg, notes) }] }
      } catch (err) {
        return errorResult(err)
      }
    },
  )

  server.registerTool(
    'remote_edit',
    {
      description:
        'Replace an exact string in a file on the remote server. Same contract as the Edit tool: remote_read the file first; ' +
        'old_string must match exactly once, otherwise add surrounding context or set replace_all: true.',
      inputSchema: {
        file_path: z.string().min(1).describe('Path on the remote server (relative to remoteRoot, or absolute within it).'),
        old_string: z.string().min(1).describe('The exact text to replace, including whitespace.'),
        new_string: z.string().describe('The replacement text (must differ from old_string).'),
        replace_all: z.boolean().optional().describe('Replace every occurrence of old_string (default false).'),
      },
      _meta: ALWAYS_LOAD,
    },
    async (args) => {
      try {
        const connection = await loadConnectionForCall(ctx)
        const { result, notes } = await ctx.pool.editText(connection, {
          path: args.file_path,
          oldString: args.old_string,
          newString: args.new_string,
          replaceAll: args.replace_all,
        })
        let msg = `The file ${result.path} has been updated (${result.occurrences} occurrence${result.occurrences === 1 ? '' : 's'} replaced).`
        if (result.changedSinceRead) {
          msg += ' The file had changed since you last read it; remote_read it again before edits that depend on surrounding content.'
        }
        return { content: [{ type: 'text', text: withNotes(msg, notes) }] }
      } catch (err) {
        return errorResult(err)
      }
    },
  )
}
