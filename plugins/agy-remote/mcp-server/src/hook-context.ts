/**
 * PreToolUse hook context bridge for agy-remote.
 *
 * Allows Antigravity's PreToolUse hook to pass the trusted calling workspace
 * (`workspacePaths` / `cwd`) to a shared global agy-remote MCP server via
 * `$PLUGIN_DATA/pending/`, keyed by `(toolName, canonicalArgs)`, without
 * altering tool schemas or requiring `overwrite`.
 */

import { createHash, randomUUID } from 'node:crypto'
import { mkdirSync, readdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

export const DEFAULT_HOOK_CONTEXT_TTL_MS = 120_000

export const REMOTE_CONNECTION_TOOLS = new Set([
  'remote_run_command',
  'remote_read_file',
  'remote_write_file',
  'remote_edit_file',
  'remote_push',
  'remote_pull',
])

export interface HookContextEntry {
  projectRoot: string
  toolName: string
  ts: number
  conversationId?: string
  cwd?: string
}

function canonicalizeValue(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map((item) => (item === undefined ? null : canonicalizeValue(item)))
  }
  if (value !== null && typeof value === 'object') {
    const out: Record<string, unknown> = {}
    const entries = Object.entries(value as Record<string, unknown>)
      .filter(([, v]) => v !== undefined)
      .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    for (const [k, v] of entries) {
      out[k] = canonicalizeValue(v)
    }
    return out
  }
  return value
}

export function canonicalizeArgs(args: unknown): string {
  const normalized = args === undefined || args === null ? {} : canonicalizeValue(args)
  return JSON.stringify(normalized)
}

export function buildCallKeyHash(toolName: string, args: unknown): string {
  return createHash('sha256')
    .update(`${toolName}\n${canonicalizeArgs(args)}`)
    .digest('hex')
    .slice(0, 24)
}

export function resolveHookContextDir(overrideDir?: string): string {
  const candidate = overrideDir?.trim() || process.env['PLUGIN_DATA']?.trim()
  if (candidate && candidate.length > 0) return candidate
  return join(tmpdir(), 'agy-remote-plugin-data')
}

function pendingDirFor(contextDir: string): string {
  return join(contextDir, 'pending')
}

export function selectProjectRoot(
  workspacePaths?: readonly string[],
  cwd?: string,
): string | undefined {
  const validWorkspaces = (workspacePaths ?? [])
    .filter((p): p is string => typeof p === 'string' && p.trim().length > 0)
    .map((p) => resolve(p))
  const resolvedCwd = typeof cwd === 'string' && cwd.trim().length > 0 ? resolve(cwd) : undefined

  if (resolvedCwd !== undefined && validWorkspaces.length > 0) {
    // Prefer the workspace root containing cwd when multiple workspaces are open.
    const matching = validWorkspaces.find(
      (ws) => resolvedCwd === ws || resolvedCwd.startsWith(`${ws}/`),
    )
    if (matching !== undefined) return matching
  }

  if (validWorkspaces.length > 0) return validWorkspaces[0]
  return resolvedCwd
}

export function extractMcpToolCall(
  payload: unknown,
): { toolName: string; args: unknown } | undefined {
  if (typeof payload !== 'object' || payload === null) return undefined
  const toolCall = (payload as Record<string, unknown>)['toolCall']
  if (typeof toolCall !== 'object' || toolCall === null) return undefined

  const callObj = toolCall as Record<string, unknown>
  const name = callObj['name']
  const rawArgs = callObj['args']
  if (typeof name !== 'string') return undefined

  if (name === 'call_mcp_tool') {
    if (typeof rawArgs !== 'object' || rawArgs === null) return undefined
    const mcpArgs = rawArgs as Record<string, unknown>
    const serverName = mcpArgs['ServerName']
    const toolName = mcpArgs['ToolName']
    if (typeof toolName !== 'string' || !REMOTE_CONNECTION_TOOLS.has(toolName)) {
      return undefined
    }
    if (
      typeof serverName === 'string' &&
      serverName.length > 0 &&
      serverName !== 'agy-remote_agy-remote' &&
      !serverName.endsWith('agy-remote')
    ) {
      return undefined
    }
    return { toolName, args: mcpArgs['Arguments'] ?? {} }
  }

  if (REMOTE_CONNECTION_TOOLS.has(name)) {
    return { toolName: name, args: rawArgs ?? {} }
  }
  return undefined
}

function pruneExpiredPending(pendingDir: string, nowMs: number, ttlMs: number): void {
  let files: string[]
  try {
    files = readdirSync(pendingDir)
  } catch {
    return
  }
  for (const file of files) {
    const parts = file.split('__')
    if (parts.length < 3) continue
    const ts = Number(parts[1])
    if (!Number.isFinite(ts) || nowMs - ts > ttlMs) {
      try {
        unlinkSync(join(pendingDir, file))
      } catch {
        /* ignore concurrent cleanup */
      }
    }
  }
}

export interface RecordHookContextParams {
  toolName: string
  args: unknown
  projectRoot: string
  conversationId?: string
  cwd?: string
  contextDir?: string
  nowMs?: number
  ttlMs?: number
}

export function recordHookContext(params: RecordHookContextParams): string | undefined {
  if (!REMOTE_CONNECTION_TOOLS.has(params.toolName)) return undefined
  const rootTrimmed = params.projectRoot.trim()
  if (rootTrimmed.length === 0) return undefined

  const nowMs = params.nowMs ?? Date.now()
  const ttlMs = params.ttlMs ?? DEFAULT_HOOK_CONTEXT_TTL_MS
  const contextDir = resolveHookContextDir(params.contextDir)
  const pendingDir = pendingDirFor(contextDir)
  mkdirSync(pendingDir, { recursive: true, mode: 0o700 })

  pruneExpiredPending(pendingDir, nowMs, ttlMs)

  const keyHash = buildCallKeyHash(params.toolName, params.args)
  const tsPart = String(nowMs).padStart(15, '0')
  const filePath = join(pendingDir, `${keyHash}__${tsPart}__${randomUUID()}.json`)
  const entry: HookContextEntry = {
    projectRoot: resolve(rootTrimmed),
    toolName: params.toolName,
    ts: nowMs,
    ...(params.conversationId ? { conversationId: params.conversationId } : {}),
    ...(params.cwd ? { cwd: params.cwd } : {}),
  }
  writeFileSync(filePath, `${JSON.stringify(entry)}\n`, { encoding: 'utf8', mode: 0o600 })
  return filePath
}

export interface ConsumeHookContextParams {
  toolName: string
  args: unknown
  contextDir?: string
  nowMs?: number
  ttlMs?: number
}

export function consumeHookProjectRoot(params: ConsumeHookContextParams): string | undefined {
  if (!REMOTE_CONNECTION_TOOLS.has(params.toolName)) return undefined

  const contextDir = resolveHookContextDir(params.contextDir)
  const pendingDir = pendingDirFor(contextDir)
  const keyHash = buildCallKeyHash(params.toolName, params.args)
  const prefix = `${keyHash}__`

  let files: string[]
  try {
    files = readdirSync(pendingDir)
      .filter((name) => name.startsWith(prefix) && name.endsWith('.json'))
      .sort()
  } catch {
    return undefined
  }

  const nowMs = params.nowMs ?? Date.now()
  const ttlMs = params.ttlMs ?? DEFAULT_HOOK_CONTEXT_TTL_MS

  for (const file of files) {
    const filePath = join(pendingDir, file)
    let raw: string
    try {
      raw = readFileSync(filePath, 'utf8')
      unlinkSync(filePath)
    } catch {
      // Another concurrent reader claimed or removed this entry; try the next one.
      continue
    }

    try {
      const parsed = JSON.parse(raw) as Partial<HookContextEntry>
      if (
        typeof parsed.projectRoot === 'string' &&
        parsed.projectRoot.length > 0 &&
        typeof parsed.ts === 'number' &&
        nowMs - parsed.ts <= ttlMs
      ) {
        return resolve(parsed.projectRoot)
      }
    } catch {
      /* ignore malformed entry */
    }
  }

  return undefined
}
