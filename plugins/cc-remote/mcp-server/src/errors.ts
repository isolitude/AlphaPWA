/**
 * Typed remote errors and path-boundary resolution helpers.
 */

import { isAbsolute, posix, relative, resolve } from 'node:path'

export type RemoteErrorCode =
  | 'REMOTE_CONFIG_MISSING'
  | 'REMOTE_CONFIG_INVALID'
  | 'REMOTE_AUTH_UNSUPPORTED'
  | 'REMOTE_AUTH_FAILED'
  | 'REMOTE_HOST_KEY_MISMATCH'
  | 'REMOTE_CONNECT_FAILED'
  | 'REMOTE_PERMISSION_DENIED'
  | 'REMOTE_NOT_FOUND'
  | 'REMOTE_ALREADY_EXISTS'
  | 'REMOTE_NOT_TEXT'
  | 'REMOTE_TOO_LARGE'
  | 'REMOTE_IO_ERROR'
  | 'REMOTE_ABORTED'
  | 'LOCAL_NOT_FOUND'
  | 'LOCAL_ALREADY_EXISTS'
  | 'LOCAL_PERMISSION_DENIED'
  | 'TASK_NOT_FOUND'
  | 'READ_REQUIRED'
  | 'FILE_MODIFIED'
  | 'EDIT_NOT_UNIQUE'

export class RemoteError extends Error {
  readonly code: RemoteErrorCode

  constructor(message: string, code: RemoteErrorCode, options?: ErrorOptions) {
    super(message, options)
    this.name = 'RemoteError'
    this.code = code
  }
}

export function messageOf(cause: unknown): string {
  return cause instanceof Error ? cause.message : String(cause)
}

/**
 * Resolve a remote file path against `remoteRoot`, rejecting any `..` or
 * absolute path escape outside `remoteRoot`.
 */
export function resolveRemotePath(remoteRoot: string, targetPath: string): string {
  const joined = targetPath.startsWith('/') ? targetPath : `${remoteRoot}/${targetPath}`
  const normalized = posix.normalize(joined).replace(/\/+$/, '') || '/'
  const root = posix.normalize(remoteRoot).replace(/\/+$/, '') || '/'
  if (root !== '/' && normalized !== root && !normalized.startsWith(`${root}/`)) {
    throw new RemoteError(
      `path '${targetPath}' escapes remoteRoot '${remoteRoot}'`,
      'REMOTE_PERMISSION_DENIED',
    )
  }
  return normalized
}

/**
 * Resolve the remote working directory for `remote_run_command`.
 * Relative paths resolve against `remoteRoot`; absolute paths are normalized as given.
 */
export function resolveRemoteCwd(remoteRoot: string, workdir?: string): string {
  if (workdir === undefined || workdir.length === 0) {
    return posix.normalize(remoteRoot)
  }
  return posix.normalize(workdir.startsWith('/') ? workdir : `${remoteRoot}/${workdir}`)
}

/**
 * Resolve a local workspace path against `projectRoot`, rejecting any escape
 * outside the active project directory.
 */
export function resolveLocalPath(projectRoot: string, localPath: string): string {
  const root = resolve(projectRoot)
  const resolved = isAbsolute(localPath) ? resolve(localPath) : resolve(root, localPath)
  const rel = relative(root, resolved)
  if (rel === '..' || rel.startsWith('../') || rel.startsWith('..\\') || isAbsolute(rel)) {
    throw new RemoteError(
      `local path '${localPath}' escapes project root '${root}'`,
      'LOCAL_PERMISSION_DENIED',
    )
  }
  return resolved
}
