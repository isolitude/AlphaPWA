/**
 * `remote_run_command` and `remote_manage_task` — aligned with agy's native
 * `run_command` and `manage_task` tools, plus wait-bridge integration for
 * zero-polling reactive wakeup.
 */

import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { z } from 'zod'
import { errorResult, loadConnectionForCall, withNotes } from './context.ts'
import type { ToolContext } from './context.ts'

function shellQuoteArg(text: string): string {
  return `'${text.split("'").join("'\\''")}'`
}

function renderRunOutput(res: {
  stdout: string
  stderr: string
  exitCode: number | null
  signal: string | null
  timedOut: boolean
}): string {
  const lines: string[] = []
  if (res.stdout.length > 0) lines.push(res.stdout.replace(/\n$/, ''))
  if (res.stderr.length > 0) {
    lines.push('[stderr]')
    lines.push(res.stderr.replace(/\n$/, ''))
  }
  if (res.timedOut) lines.push('[timed out]')
  if (res.signal !== null) lines.push(`[killed by signal: ${res.signal}]`)
  lines.push(res.exitCode === null ? '[exit status unknown]' : `[exit code: ${res.exitCode}]`)
  return lines.join('\n')
}

export function registerCommandTools(server: McpServer, ctx: ToolContext): void {
  server.registerTool(
    'remote_run_command',
    {
      description:
        'Execute a shell command on the project remote server (from <projectRoot>/.dsh/config.yml). ' +
        'Mirrors local run_command: if the command does not finish within wait_ms_before_async (or is_daemon is true), ' +
        'it continues in the background and returns a task_id plus a wait_command that you can pass to local run_command ' +
        'for zero-polling reactive wakeup when the remote task finishes.',
      inputSchema: {
        command: z.string().min(1).describe('The exact shell command to execute on the remote server.'),
        workdir: z
          .string()
          .optional()
          .describe('Remote working directory (relative paths resolve against remoteRoot; defaults to remoteRoot).'),
        wait_ms_before_async: z
          .number()
          .int()
          .min(500)
          .max(60_000)
          .optional()
          .describe('Milliseconds to wait before moving a running command to background (500-60000, default 5000).'),
        is_daemon: z
          .boolean()
          .optional()
          .describe('Set true for long-running background jobs that should return a task_id immediately.'),
        timeout_ms: z
          .number()
          .int()
          .positive()
          .optional()
          .describe('Optional hard execution timeout in milliseconds; command is killed on expiry.'),
      },
    },
    async (args) => {
      try {
        const connection = await loadConnectionForCall(ctx, 'remote_run_command', args)
        const timeoutMs = args.timeout_ms ?? (args.is_daemon ? undefined : connection.timeoutMs)
        const outcome = await ctx.tasks.runCommand(connection, {
          command: args.command,
          workdir: args.workdir,
          waitMsBeforeAsync: args.wait_ms_before_async,
          isDaemon: args.is_daemon,
          timeoutMs,
        })

        if (outcome.mode === 'completed') {
          return {
            content: [{ type: 'text', text: withNotes(renderRunOutput(outcome.result), outcome.notes) }],
          }
        }

        const sock = ctx.tasks.socketPath
        const waitCmd =
          sock !== undefined
            ? `node ${shellQuoteArg(ctx.waitScriptPath)} --sock ${shellQuoteArg(sock)} --task ${shellQuoteArg(outcome.taskId)}`
            : undefined

        const lines: string[] = [
          `Command is running in background on remote server.`,
          `task_id: ${outcome.taskId}`,
        ]
        if (waitCmd !== undefined) {
          lines.push(
            `wait_command: ${waitCmd}`,
            `To wait reactively with zero AI polling, call local run_command with this wait_command (WaitMsBeforeAsync: 5000) and end your turn.`,
          )
        }
        if (outcome.stdoutPreview.length > 0) {
          lines.push('[stdout so far]', outcome.stdoutPreview.replace(/\n$/, ''))
        }
        if (outcome.stderrPreview.length > 0) {
          lines.push('[stderr so far]', outcome.stderrPreview.replace(/\n$/, ''))
        }

        return {
          content: [{ type: 'text', text: withNotes(lines.join('\n'), outcome.notes) }],
        }
      } catch (err) {
        return errorResult(err)
      }
    },
  )

  server.registerTool(
    'remote_manage_task',
    {
      description:
        "Manage background tasks started by remote_run_command: 'list' active/recent tasks, " +
        "'status' to inspect state and incremental logs, 'send_input' to write to stdin, or 'kill' to terminate the remote process group.",
      inputSchema: {
        action: z.enum(['list', 'status', 'kill', 'send_input']).describe('Task management action.'),
        task_id: z.string().optional().describe("Task ID returned by remote_run_command (required for status, kill, send_input)."),
        input: z.string().optional().describe("Text to send to the remote process stdin (required for send_input)."),
      },
    },
    async (args) => {
      try {
        if (args.action === 'list') {
          const items = ctx.tasks.listTasks()
          if (items.length === 0) {
            return { content: [{ type: 'text', text: 'No remote tasks recorded.' }] }
          }
          const lines = items.map(
            (t) =>
              `${t.taskId} [${t.status}] (${t.host}) workdir=${t.workdir} cmd=${JSON.stringify(t.command)}` +
              (t.exitCode !== null ? ` exit_code=${t.exitCode}` : '') +
              (t.signal !== null ? ` signal=${t.signal}` : ''),
          )
          return { content: [{ type: 'text', text: lines.join('\n') }] }
        }

        if (!args.task_id) {
          return {
            isError: true,
            content: [{ type: 'text', text: `Error: task_id is required for action '${args.action}'` }],
          }
        }

        if (args.action === 'status') {
          const st = ctx.tasks.getTaskStatus(args.task_id)
          const lines: string[] = [
            `task_id: ${st.taskId}`,
            `status: ${st.status}`,
            `host: ${st.host}`,
            `started_at: ${st.startedAt}`,
          ]
          if (st.finishedAt !== undefined) lines.push(`finished_at: ${st.finishedAt}`)
          if (st.exitCode !== null) lines.push(`exit_code: ${st.exitCode}`)
          if (st.signal !== null) lines.push(`signal: ${st.signal}`)
          if (st.timedOut) lines.push('timed_out: true')
          if (st.error !== undefined) lines.push(`error: ${st.error}`)
          if (st.stdoutDelta.length > 0) {
            lines.push(st.stdoutLossy ? '[stdout (earlier bytes dropped by ring cap)]' : '[stdout delta]')
            lines.push(st.stdoutDelta.replace(/\n$/, ''))
          }
          if (st.stderrDelta.length > 0) {
            lines.push(st.stderrLossy ? '[stderr (earlier bytes dropped by ring cap)]' : '[stderr delta]')
            lines.push(st.stderrDelta.replace(/\n$/, ''))
          }
          return { content: [{ type: 'text', text: lines.join('\n') }] }
        }

        if (args.action === 'send_input') {
          if (args.input === undefined) {
            return {
              isError: true,
              content: [{ type: 'text', text: "Error: input is required for action 'send_input'" }],
            }
          }
          ctx.tasks.sendInput(args.task_id, args.input)
          return { content: [{ type: 'text', text: `Sent ${Buffer.byteLength(args.input)} bytes to task ${args.task_id}.` }] }
        }

        const killed = ctx.tasks.killTask(args.task_id)
        return { content: [{ type: 'text', text: `Task ${killed.taskId} status: ${killed.status}.` }] }
      } catch (err) {
        return errorResult(err)
      }
    },
  )
}
