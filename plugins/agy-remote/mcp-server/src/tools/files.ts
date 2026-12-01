/**
 * `remote_read_file`, `remote_write_file`, and `remote_edit_file` — aligned
 * with agy's native `read_file`, `write_file`, and `edit_file` tools.
 */

import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { z } from 'zod'
import { READ_MAX_BYTES_PER_CALL, READ_MAX_LINES_PER_CALL } from '../ssh-pool.ts'
import { errorResult, loadConnectionForCall, withNotes } from './context.ts'
import type { ToolContext } from './context.ts'

export function registerFileTools(server: McpServer, ctx: ToolContext): void {
  server.registerTool(
    'remote_read_file',
    {
      description:
        `Read a UTF-8 text file on the remote server with 1-based line numbers. ` +
        `Mirrors local read_file: each call returns at most ${READ_MAX_LINES_PER_CALL} lines or ${READ_MAX_BYTES_PER_CALL} bytes. ` +
        `Relative paths resolve against remoteRoot.`,
      inputSchema: {
        path: z.string().min(1).describe('Remote file path (relative to remoteRoot, or absolute within remoteRoot).'),
        start_line: z.number().int().min(1).optional().describe('1-based inclusive start line (defaults to 1).'),
        end_line: z.number().int().min(1).optional().describe(`1-based inclusive end line (capped at ${READ_MAX_LINES_PER_CALL} lines per call).`),
        byte_offset: z.number().int().min(0).optional().describe('Byte offset within the line range when continuing after a byte-limit truncation.'),
      },
    },
    async (args) => {
      try {
        const connection = await loadConnectionForCall(ctx, 'remote_read_file', args)
        const { result, notes } = await ctx.pool.readTextWindow(connection, {
          path: args.path,
          startLine: args.start_line,
          endLine: args.end_line,
          byteOffset: args.byte_offset,
        })

        let footer: string
        if (result.totalLines === 0) {
          footer = '(End of file - total 0 lines)'
        } else if (result.startLine > result.totalLines) {
          footer = `(Requested start_line ${result.startLine} exceeds total ${result.totalLines} lines)`
        } else if (result.nextByteOffset !== undefined) {
          footer = `(Output truncated at ${READ_MAX_BYTES_PER_CALL} bytes. Showing lines ${result.startLine}-${result.endLine} of ${result.totalLines}. Pass byte_offset: ${result.nextByteOffset} with start_line: ${result.startLine}, end_line: ${result.endLine} to continue.)`
        } else if (result.hasMoreLines) {
          footer = `(Showing lines ${result.startLine}-${result.endLine} of ${result.totalLines}. Use start_line: ${result.endLine + 1} to continue.)`
        } else {
          footer = `(End of file - total ${result.totalLines} lines)`
        }

        const body = result.text.length > 0 ? `<${result.path}>\n${result.text}\n${footer}` : `<${result.path}>\n${footer}`
        return { content: [{ type: 'text', text: withNotes(body, notes) }] }
      } catch (err) {
        return errorResult(err)
      }
    },
  )

  server.registerTool(
    'remote_write_file',
    {
      description:
        'Create a new UTF-8 text file on the remote server, overwrite an existing one (overwrite: true), or append (append: true). ' +
        'Mirrors local write_file: fails if the file already exists unless overwrite or append is true; creates parent directories automatically.',
      inputSchema: {
        path: z.string().min(1).describe('Remote file path (relative to remoteRoot, or absolute within remoteRoot).'),
        content: z.string().describe('Content to write or append.'),
        overwrite: z.boolean().optional().describe('Overwrite existing file (defaults to false). Cannot be combined with append: true.'),
        append: z.boolean().optional().describe('Append to the end of file, creating it if absent (defaults to false).'),
      },
    },
    async (args) => {
      try {
        const connection = await loadConnectionForCall(ctx, 'remote_write_file', args)
        const { result, notes } = await ctx.pool.writeText(connection, {
          path: args.path,
          content: args.content,
          overwrite: args.overwrite,
          append: args.append,
        })
        const action = result.appended ? (result.created ? 'Created and appended file' : 'Appended to file') : result.created ? 'Created file' : 'Overwrote file'
        return { content: [{ type: 'text', text: withNotes(`<${result.path}>\n${action}`, notes) }] }
      } catch (err) {
        return errorResult(err)
      }
    },
  )

  server.registerTool(
    'remote_edit_file',
    {
      description:
        'Edit an existing UTF-8 file on the remote server using exact literal replacement. ' +
        'Mirrors local edit_file: replaces every exact occurrence of target with replacement atomically.',
      inputSchema: {
        path: z.string().min(1).describe('Remote file path (relative to remoteRoot, or absolute within remoteRoot).'),
        target: z.string().min(1).describe('Exact character sequence to replace (including whitespace).'),
        replacement: z.string().describe('Replacement text (leave empty to delete target).'),
      },
    },
    async (args) => {
      try {
        const connection = await loadConnectionForCall(ctx, 'remote_edit_file', args)
        const { result, notes } = await ctx.pool.editText(connection, {
          path: args.path,
          target: args.target,
          replacement: args.replacement,
        })
        const msg = `Updated remote file ${result.path} (${result.occurrences} occurrence${result.occurrences === 1 ? '' : 's'} replaced).`
        return { content: [{ type: 'text', text: withNotes(msg, notes) }] }
      } catch (err) {
        return errorResult(err)
      }
    },
  )
}
