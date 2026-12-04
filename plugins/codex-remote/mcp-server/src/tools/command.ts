import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { z } from 'zod'
import { errorResult, loadConnectionForCall, withNotes } from './context.ts'
import type { ToolContext } from './context.ts'

const maxOutputTokens = z.number().int().min(0).max(100000).optional()

function quote(value: string): string {
  return `'${value.split("'").join("'\\''")}'`
}

export function registerCommandTools(server: McpServer, ctx: ToolContext): void {
  server.registerTool('remote_exec_command', {
    description: 'Run a command over SSH, like exec_command. Returns output and exit_code, or a numeric session_id if still running after yield_time_ms. The yield is a wait budget, never a kill timeout. Use remote_write_stdin for that remote session; native write_stdin only accepts local sessions. File viewing/search uses commands such as rg, sed and cat. Only tty:true keeps stdin open.',
    inputSchema: {
      cmd: z.string().min(1).describe('Shell command to run remotely.'),
      workdir: z.string().min(1).optional().describe('Remote working directory; relative to remoteRoot, default remoteRoot.'),
      shell: z.string().min(1).optional().describe('Remote shell executable; default /bin/bash.'),
      login: z.boolean().optional().describe('Use a login shell (default true).'),
      tty: z.boolean().optional().describe('Allocate a remote PTY and keep stdin open (default false).'),
      yield_time_ms: z.number().int().min(0).max(30000).optional().describe('Wait before yielding, in ms (default 10000, max 30000).'),
      max_output_tokens: maxOutputTokens.describe('Approximate output token budget (default 10000).'),
    },
  }, async (args) => {
    try {
      const connection = await loadConnectionForCall(ctx)
      const { result, notes } = await ctx.tasks.exec(connection, args)
      const sock = ctx.tasks.socketPath
      const payload = {
        ...result,
        ...(result.session_id !== undefined && sock ? {
          wait_command: `${quote(process.execPath)} ${quote(ctx.waitScriptPath)} --sock ${quote(sock)} --session ${result.session_id}`,
        } : {}),
      }
      return { content: [{ type: 'text' as const, text: withNotes(JSON.stringify(payload), notes) }], structuredContent: payload }
    } catch (err) { return errorResult(err) }
  })

  server.registerTool('remote_write_stdin', {
    description: 'Like write_stdin for a session_id returned by remote_exec_command. Empty chars waits and returns new output; tty:true sessions also accept input and Ctrl-C (chars:"\\u0003"). A running session_id remains valid; an exited session returns exit_code and is removed. For long quiet jobs, use the returned wait_command through local exec_command instead of frequent status calls.',
    inputSchema: {
      session_id: z.number().int().positive().describe('Remote session ID, never a local exec_command session ID.'),
      chars: z.string().optional().describe('Input for a TTY session; omit or use empty string to wait without writing.'),
      yield_time_ms: z.number().int().min(0).max(300000).optional().describe('Wait budget in ms; defaults to 250 with input, 5000 without. Keep below your MCP tool timeout.'),
      max_output_tokens: maxOutputTokens,
    },
  }, async (args) => {
    try {
      const result = await ctx.tasks.writeStdin(args)
      return { content: [{ type: 'text' as const, text: JSON.stringify(result) }], structuredContent: { ...result } }
    } catch (err) { return errorResult(err) }
  })
}
