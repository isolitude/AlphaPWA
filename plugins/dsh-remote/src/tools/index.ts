/**
 * Model-facing remote SSH tools over `ctx.remote`: `remote_exec`,
 * `remote_read`, `remote_write`, `remote_edit`, `remote_push`, `remote_pull`.
 * Each tool resolves `<session cwd>/.dsh/config.yml` into a fully-explicit
 * {@link RemoteConnection} and delegates to the mounted provider. Defaults live
 * here (`timeoutMs` and the transfer cap default to 60s / 256 MiB unless the
 * project config overrides them); failures surface as typed, stable messages.
 * @module dsh-remote/tools
 */

import type { Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import { loadRemoteConnection } from './config.ts'
import { applyExecTool } from './exec.ts'
import { applyReadTool, applyWriteTool, applyEditTool } from './files.ts'
import { applyPushTool, applyPullTool } from './transfer.ts'

/** Cordis plugin name used by loader diagnostics. */
export const name = 'remote-tools'

/**
 * Services required by the remote tool suite. `jobs` is read opportunistically
 * through `ctx.get('jobs')`, so a composition without a job registry keeps the
 * foreground tools and simply does not advertise `run_in_background`.
 */
export const inject = ['tools', 'remote', 'systemPrompt']

/** Plugin config (all optional — `Config` supplies the defaults). */
export interface Config {
  /** Default command deadline in milliseconds. Default 60s. */
  timeoutMs?: number
  /** Maximum lines returned by one `remote_read` call. Default 2000. */
  readLimit?: number
  /** Default transfer cap in bytes. Default 256 MiB. */
  maxTransferBytes?: number
  /** Default remote working directory for `remote_exec`. Default = config.remoteRoot. */
  workdir?: string
}

export const Config: z<Config> = z.object({
  timeoutMs: z.number().default(60_000),
  readLimit: z.number().default(2000),
  maxTransferBytes: z.number().default(256 * 1024 * 1024),
  workdir: z.string(),
})

/**
 * Placement of the remote tools' prompt section. The section sits with the other
 * tool guidance, after the shell and file tools whose semantics these mirror.
 */
export const REMOTE_TOOLS_PROMPT_ORDER = 1050

/** The shape after schemastery applied the defaults. */
type ResolvedConfig = Required<Omit<Config, 'workdir'>> & Pick<Config, 'workdir'>

/** Every tunable must be a positive finite number.
 * @param name - the config field, for the failure message.
 * @param value - the resolved value.
 */
function assertPositiveNumber(name: string, value: number): void {
  if (!Number.isFinite(value) || value <= 0) {
    throw new Error(`remote-tools: ${name} must be a positive finite number`)
  }
}

/**
 * Register the full `remote_*` tool suite.
 * @param ctx - the plugin context that receives the tool registrations and the prompt section.
 * @param config - optional limits; the schema supplies every default.
 */
export function apply(ctx: Context, config: Config = {}): void {
  // Resolve defaults here as well as through the loader: `apply` is also
  // reachable from a hand-written cordis.yml entry that passes no config.
  const resolved = Config(config) as ResolvedConfig
  assertPositiveNumber('timeoutMs', resolved.timeoutMs)
  assertPositiveNumber('readLimit', resolved.readLimit)
  assertPositiveNumber('maxTransferBytes', resolved.maxTransferBytes)
  // Cross-call guidance belongs in the prompt rather than one-call schema prose.
  ctx.systemPrompt.section({
    name: 'tool:remote',
    order: REMOTE_TOOLS_PROMPT_ORDER,
    text: 'Use the remote_* tools to execute commands and transfer files on the server configured by this project: '
      + 'remote_exec runs a shell command, remote_read/write/edit manage remote text files, '
      + 'remote_push uploads a local file (scripts), remote_pull downloads a remote file (results). '
      + 'Paths are relative to the configured remote root unless absolute; overwrites require explicit overwrite: true. '
      + 'The configuration is <session cwd>/.dsh/config.yml only — no parent or child directory is searched. '
      + 'A first connection records the server host key in <session cwd>/.dsh/known_hosts.json; '
      + 'if a later connection reports that the host key changed, stop and ask the user before doing anything else.',
  })
  // Load the connection inside each execution so per-call session context and
  // freshly rotated credentials apply; never cache it at registration.
  const connectionLoader = loadRemoteConnection
  // The background surface follows the registry. `remote_exec` advertises and
  // enforces `run_in_background` for as long as `ctx.jobs` is composed, and
  // falls back to foreground-only otherwise, mirroring the shell tools.
  applyExecTool(ctx, {
    connectionLoader,
    defaultTimeoutMs: resolved.timeoutMs,
    defaultWorkdir: resolved.workdir,
  }, ctx.get('jobs'))
  applyReadTool(ctx, { connectionLoader, defaultLimit: resolved.readLimit })
  applyWriteTool(ctx, { connectionLoader })
  applyEditTool(ctx, { connectionLoader })
  applyPushTool(ctx, { connectionLoader, defaultMaxTransferBytes: resolved.maxTransferBytes })
  applyPullTool(ctx, { connectionLoader, defaultMaxTransferBytes: resolved.maxTransferBytes })
}

export {
  execDefaultTimeoutMs,
} from './exec.ts'
export {
  readDefaultLimit,
} from './files.ts'
export {
  transferDefaultMaxBytes,
} from './transfer.ts'
export type {
  ConnectionLoader,
} from './connection.ts'
