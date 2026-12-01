/**
 * Per-session record of which remote files `remote_read` has returned in full,
 * mirroring Claude Code's read-before-write rule for Write and Edit.
 *
 * An entry stores the size and mtime seen at read time. `remote_write` refuses
 * to replace an existing file that has no entry or whose size/mtime moved since
 * the read. `remote_edit` only needs an entry: like the built-in Edit tool, it
 * proceeds when the file changed but `old_string` still matches exactly once.
 */

export interface FileFingerprint {
  size: number
  mtime: number
}

export class ReadLedger {
  private readonly seen = new Map<string, FileFingerprint>()

  static key(poolKey: string, resolvedPath: string): string {
    return `${poolKey}\n${resolvedPath}`
  }

  record(key: string, fingerprint: FileFingerprint): void {
    this.seen.set(key, fingerprint)
  }

  get(key: string): FileFingerprint | undefined {
    return this.seen.get(key)
  }

  clear(): void {
    this.seen.clear()
  }
}

export function sameFingerprint(a: FileFingerprint, b: FileFingerprint): boolean {
  return a.size === b.size && a.mtime === b.mtime
}
