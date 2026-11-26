/**
 * The one place a `remote_*` executor obtains its connection: each execution
 * resolves the calling session's project configuration lazily, so a rotated
 * credential or an edited `.dsh/config.yml` applies on the next call.
 * @module dsh-remote/tools/connection
 */

import type { Context } from '@deepseek-ai/cordis'
import type { Session } from '@deepseek-ai/dsh-session'
import type { RemoteConnection } from '../executor.ts'
import { RemoteError } from '../executor.ts'
import { configPathOf, projectDirOf } from './config.ts'

/** Resolve the remote connection for one tool call, or `undefined` when the project configures none. */
export type ConnectionLoader = (
  ctx: Context,
  session: Session,
) => Promise<RemoteConnection | undefined>

/**
 * Load the connection for one execution, or raise the loud missing-config error.
 * @param ctx - the tool execution context.
 * @param session - the invoking session, whose cwd names the project directory.
 * @param loader - resolves the connection for the call, or `undefined` when no remote config applies.
 * @returns the resolved connection.
 * @throws {@link RemoteError} with `REMOTE_CONNECT_FAILED` when the loader returns no connection.
 */
export async function requireConnection(
  ctx: Context,
  session: Session,
  loader: ConnectionLoader,
): Promise<RemoteConnection> {
  const connection = await loader(ctx, session)
  if (connection === undefined) {
    const cwd = session.header.cwd
    const expected = cwd === undefined
      ? '<session cwd>/.dsh/config.yml'
      : configPathOf(projectDirOf(cwd))
    throw new RemoteError(
      `no remote configuration found: add a 'remote:' block to ${expected}. `
      + 'Only that file is read for this session; parent and child directories are not searched.',
      'REMOTE_CONNECT_FAILED',
    )
  }
  return connection
}
