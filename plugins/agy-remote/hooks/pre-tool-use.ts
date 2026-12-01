/**
 * Antigravity PreToolUse hook for agy-remote.
 *
 * Captures the trusted calling workspace (`workspacePaths` / `cwd`) from the
 * hook stdin payload and records it in `$PLUGIN_DATA/pending/` keyed by
 * `(toolName, canonicalArgs)` so a shared agy-remote MCP process resolves the
 * caller's `.dsh/config.yml` without modifying tool arguments.
 */

import { readFileSync } from 'node:fs'
import {
  extractMcpToolCall,
  recordHookContext,
  selectProjectRoot,
} from '../mcp-server/src/hook-context.ts'

function allow(): void {
  process.stdout.write('{"decision":"allow"}\n')
}

function main(): void {
  let raw = ''
  try {
    raw = readFileSync(0, 'utf8')
  } catch {
    allow()
    return
  }

  let payload: unknown
  try {
    payload = JSON.parse(raw)
  } catch {
    allow()
    return
  }

  const extracted = extractMcpToolCall(payload)
  if (extracted === undefined) {
    allow()
    return
  }

  const record = payload as Record<string, unknown>
  const workspacePaths = Array.isArray(record['workspacePaths'])
    ? (record['workspacePaths'] as string[])
    : undefined
  const cwd = typeof record['cwd'] === 'string' ? record['cwd'] : undefined
  const conversationId =
    typeof record['conversationId'] === 'string' ? record['conversationId'] : undefined

  const projectRoot = selectProjectRoot(workspacePaths, cwd)
  if (projectRoot !== undefined) {
    try {
      recordHookContext({
        toolName: extracted.toolName,
        args: extracted.args,
        projectRoot,
        conversationId,
        cwd,
      })
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err)
      process.stderr.write(`agy-remote pre-tool-use warning: ${msg}\n`)
    }
  }

  allow()
}

main()
