/**
 * `remote_bash`, `remote_task_output`, `remote_task_stop`: the remote
 * counterparts of Claude Code's Bash tool and its background-task controls.
 */

import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { z } from 'zod'
import { errorResult, loadConnectionForCall, withNotes } from './context.ts'
import type { ToolContext } from './context.ts'

export const DEFAULT_TIMEOUT_MS = 120_000
export const MAX_TIMEOUT_MS = 600_000
/** Inline output ceiling, matching the built-in Bash tool's ~30,000 characters. */
export const MAX_INLINE_CHARS = 30_000

const ALWAYS_LOAD = { 'anthropic/alwaysLoad': true }

function shellQuoteArg(text: string): string {
  return `'${text.split("'").join("'\\''")}'`
}

function clip(text: string): string {
  const trimmed = text.replace(/\n$/, '')
  if (trimmed.length <= MAX_INLINE_CHARS) return trimmed
  return `[output truncated: showing the last ${MAX_INLINE_CHARS} of ${trimmed.length} characters]\n${trimmed.slice(-MAX_INLINE_CHARS)}`
}

function renderRunOutput(res: {
  stdout: string
  stderr: string
  exitCode: number | null
  signal: string | null
}): string {
  const lines: string[] = []
  if (res.stdout.length > 0) lines.push(clip(res.stdout))
  if (res.stderr.length > 0) {
    lines.push('[stderr]')
    lines.push(clip(res.stderr))
  }
  if (res.signal !== null) lines.push(`[killed by signal: ${res.signal}]`)
  lines.push(res.exitCode === null ? '[exit status unknown]' : `[exit code: ${res.exitCode}]`)
  return lines.join('\n')
}

export function registerCommandTools(server: McpServer, ctx: ToolContext): void {
  server.registerTool(
    'remote_bash',
    {
      description:
        'Run a bash command on the project remote server, starting in remoteRoot. Same contract as the Bash tool: ' +
        'timeout is in milliseconds (default 120000, max 600000); a foreground command still running at the timeout ' +
        'moves to the background instead of being killed. Use run_in_background for long jobs. A background result ' +
        'includes a task_id and a wait_command: run that wait_command with Bash (run_in_background: true), then end your turn.',
      inputSchema: {
        command: z.string().min(1).describe('The command to execute on the remote server.'),
        description: z.string().optional().describe('Short description of what the command does.'),
        timeout: z
          .number()
          .int()
          .min(1)
          .max(MAX_TIMEOUT_MS)
          .optional()
          .describe(`Foreground budget in milliseconds (max ${MAX_TIMEOUT_MS}, default ${DEFAULT_TIMEOUT_MS}).`),
        run_in_background: z.boolean().optional().describe('Start the command as a background task and return immediately.'),
      },
      _meta: ALWAYS_LOAD,
    },
    async (args) => {
      try {
        const connection = await loadConnectionForCall(ctx)
        const timeoutMs = args.timeout ?? DEFAULT_TIMEOUT_MS
        const outcome = await ctx.tasks.runCommand(connection, {
          command: args.command,
          timeoutMs,
          runInBackground: args.run_in_background,
        })

        if (outcome.mode === 'completed') {
          return { content: [{ type: 'text', text: withNotes(renderRunOutput(outcome.result), outcome.notes) }] }
        }

        const lines: string[] = [
          outcome.movedAfterTimeout
            ? `Command did not complete within its ${Math.round(timeoutMs / 1000)}s timeout and was moved to the background.`
            : 'Command is running in the background on the remote server.',
          `task_id: ${outcome.taskId}`,
        ]
        const sock = ctx.tasks.socketPath
        if (sock !== undefined) {
          const waitCmd = `node ${shellQuoteArg(ctx.waitScriptPath)} --sock ${shellQuoteArg(sock)} --task ${shellQuoteArg(outcome.taskId)}`
          lines.push(
            `wait_command: ${waitCmd}`,
            'To be woken when it finishes without polling, run wait_command with the Bash tool (run_in_background: true) and end your turn.',
          )
        }
        lines.push('Use remote_task_output to read new output and remote_task_stop to terminate it.')
        if (outcome.stdoutPreview.length > 0) lines.push('[stdout so far]', clip(outcome.stdoutPreview))
        if (outcome.stderrPreview.length > 0) lines.push('[stderr so far]', clip(outcome.stderrPreview))
        return { content: [{ type: 'text', text: withNotes(lines.join('\n'), outcome.notes) }] }
      } catch (err) {
        return errorResult(err)
      }
    },
  )

  server.registerTool(
    'remote_task_output',
    {
      description:
        'Show the state of a background task started by remote_bash, plus output produced since the last call. Omit task_id to list all tasks.',
      inputSchema: {
        task_id: z.string().optional().describe('Task ID returned by remote_bash. Omit to list tasks.'),
      },
      _meta: ALWAYS_LOAD,
    },
    (args) => {
      try {
        if (args.task_id === undefined) {
          const items = ctx.tasks.listTasks()
          if (items.length === 0) return { content: [{ type: 'text', text: 'No remote tasks recorded.' }] }
          const rows = items.map(
            (t) =>
              `${t.taskId} [${t.status}] cmd=${JSON.stringify(t.command)}` +
              (t.exitCode !== null ? ` exit_code=${t.exitCode}` : '') +
              (t.signal !== null ? ` signal=${t.signal}` : ''),
          )
          return { content: [{ type: 'text', text: rows.join('\n') }] }
        }

        const st = ctx.tasks.getTaskStatus(args.task_id)
        const lines: string[] = [`task_id: ${st.taskId}`, `status: ${st.status}`, `started_at: ${st.startedAt}`]
        if (st.finishedAt !== undefined) lines.push(`finished_at: ${st.finishedAt}`)
        if (st.exitCode !== null) lines.push(`exit_code: ${st.exitCode}`)
        if (st.signal !== null) lines.push(`signal: ${st.signal}`)
        if (st.error !== undefined) lines.push(`error: ${st.error}`)
        if (st.stdoutDelta.length > 0) {
          lines.push(st.stdoutLossy ? '[stdout (earlier bytes dropped by ring cap)]' : '[stdout]', clip(st.stdoutDelta))
        }
        if (st.stderrDelta.length > 0) {
          lines.push(st.stderrLossy ? '[stderr (earlier bytes dropped by ring cap)]' : '[stderr]', clip(st.stderrDelta))
        }
        return { content: [{ type: 'text', text: lines.join('\n') }] }
      } catch (err) {
        return errorResult(err)
      }
    },
  )

  server.registerTool(
    'remote_task_stop',
    {
      description: 'Stop a running background task started by remote_bash (SIGTERM, then SIGKILL after a grace period).',
      inputSchema: {
        task_id: z.string().min(1).describe('Task ID returned by remote_bash.'),
      },
      _meta: ALWAYS_LOAD,
    },
    (args) => {
      try {
        const killed = ctx.tasks.killTask(args.task_id)
        return { content: [{ type: 'text', text: `Task ${killed.taskId} status: ${killed.status}.` }] }
      } catch (err) {
        return errorResult(err)
      }
    },
  )
}
