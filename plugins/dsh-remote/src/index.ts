/**
 * `dsh-remote`: project-bound remote SSH execution for DeepSeek Harness.
 *
 * One plugin package carries both halves of the capability seam. As a bundle it
 * inserts `ctx.remote` (the SSH2 provider) on the Host plane and the six
 * `remote_*` tools beside it; the tools resolve `<session cwd>/.dsh/config.yml`
 * for every call, and host keys are trusted on first use into
 * `<session cwd>/.dsh/known_hosts.json`. Nothing is configured at the plugin
 * level that a project may want to decide for itself.
 *
 * @module dsh-remote
 */

import type { Context } from '@deepseek-ai/cordis'
import { Ssh2RemoteExecutor } from './provider.ts'
import { apply as applyTools } from './tools/index.ts'

export { Ssh2RemoteExecutor } from './provider.ts'
export type { Config as ProviderConfig } from './provider.ts'
export {
  configPathOf,
  knownHostsPathOf,
  loadRemoteConnection,
  projectDirOf,
} from './tools/config.ts'
export type { RemoteConfigFile } from './tools/config.ts'
export { fingerprintSha256Base64, normalizeFingerprint, verifyOrTrustHostKey } from './known-hosts.ts'
export type { HostKeyRole, HostKeyVerifyOutcome } from './known-hosts.ts'

/**
 * Mount the SSH2 provider and the model-facing tools in one context. The bundle
 * patch mounts the two halves as separate rows so an operator can disable either
 * one, and this export composes them for a hand-written `cordis.yml` entry.
 * @param ctx - the plugin context that receives `ctx.remote` and the tools.
 */
export function apply(ctx: Context): void {
  ctx.plugin(Ssh2RemoteExecutor)
  applyTools(ctx, {})
}

export { applyTools }
