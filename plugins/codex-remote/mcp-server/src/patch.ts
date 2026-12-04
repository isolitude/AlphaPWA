/** Codex apply_patch grammar, independent of the remote machine's installed tools. */
import { RemoteError } from './errors.ts'

interface Hunk {
  heading?: string
  before: string[]
  after: string[]
  eof: boolean
}

export type PatchOperation =
  | { kind: 'add'; path: string; content: string }
  | { kind: 'delete'; path: string }
  | { kind: 'update'; path: string; moveTo?: string; hunks: Hunk[] }

function invalid(message: string): never {
  throw new RemoteError(`Invalid patch: ${message}`, 'PATCH_INVALID')
}

export function parsePatch(patch: string): PatchOperation[] {
  const lines = patch.trim().split(/\r?\n/)
  if (lines[0] !== '*** Begin Patch' || lines.at(-1) !== '*** End Patch') {
    invalid('expected *** Begin Patch and *** End Patch')
  }
  const operations: PatchOperation[] = []
  let i = 1
  const pathFrom = (prefix: string): string => {
    const path = lines[i++]!.slice(prefix.length)
    if (!path || path.includes('\0')) invalid('file path must not be empty or contain NUL')
    return path
  }
  while (i < lines.length - 1) {
    if (lines[i]!.startsWith('*** Add File: ')) {
      const path = pathFrom('*** Add File: ')
      const content: string[] = []
      while (i < lines.length - 1 && lines[i]!.startsWith('+')) content.push(lines[i++]!.slice(1))
      operations.push({ kind: 'add', path, content: content.length ? `${content.join('\n')}\n` : '' })
    } else if (lines[i]!.startsWith('*** Delete File: ')) {
      operations.push({ kind: 'delete', path: pathFrom('*** Delete File: ') })
    } else if (lines[i]!.startsWith('*** Update File: ')) {
      const path = pathFrom('*** Update File: ')
      const moveTo = lines[i]?.startsWith('*** Move to: ') ? pathFrom('*** Move to: ') : undefined
      const hunks: Hunk[] = []
      while (i < lines.length - 1 && !lines[i]!.startsWith('*** ')) {
        let heading: string | undefined
        if (lines[i] === '@@') i += 1
        else if (lines[i]!.startsWith('@@ ')) heading = lines[i++]!.slice(3)
        else if (hunks.length > 0) invalid(`expected @@ at line ${i + 1}`)
        const before: string[] = []
        const after: string[] = []
        while (i < lines.length - 1 && !lines[i]!.startsWith('@@') && !lines[i]!.startsWith('*** ')) {
          const line = lines[i++]!
          if (line.startsWith('+')) after.push(line.slice(1))
          else if (line.startsWith('-')) before.push(line.slice(1))
          else if (line.startsWith(' ') || line === '') {
            before.push(line.slice(1))
            after.push(line.slice(1))
          } else invalid(`unexpected hunk line ${i}`)
        }
        const eof = lines[i] === '*** End of File'
        if (eof) i += 1
        if (!before.length && !after.length) invalid(`empty hunk for ${path}`)
        hunks.push({ heading, before, after, eof })
      }
      if (!hunks.length) invalid(`no hunks for ${path}`)
      operations.push({ kind: 'update', path, moveTo, hunks })
    } else invalid(`unexpected line ${i + 1}: ${lines[i]}`)
  }
  if (!operations.length) invalid('no files to change')
  return operations
}

function findLines(lines: string[], wanted: string[], start: number, eof = false): number {
  if (!wanted.length) return lines.length
  const first = eof ? lines.length - wanted.length : start
  for (const normalize of [(s: string) => s, (s: string) => s.trimEnd(), (s: string) => s.trim()]) {
    for (let at = Math.max(start, first); at <= lines.length - wanted.length; at += 1) {
      if (wanted.every((s, n) => normalize(s) === normalize(lines[at + n]!))) return at
      if (eof) break
    }
  }
  return -1
}

export function updateText(text: string, operation: Extract<PatchOperation, { kind: 'update' }>): string {
  const lines = text.split(/\r?\n/)
  if (lines.at(-1) === '') lines.pop()
  let cursor = 0
  for (const hunk of operation.hunks) {
    if (hunk.heading !== undefined) {
      const at = findLines(lines, [hunk.heading], cursor)
      if (at < 0) invalid(`context '${hunk.heading}' not found in ${operation.path}`)
      cursor = at + 1
    }
    let before = hunk.before
    let after = hunk.after
    let at = findLines(lines, before, cursor, hunk.eof)
    // Codex accepts a final empty context line even when the file has no final newline.
    if (at < 0 && before.at(-1) === '') {
      before = before.slice(0, -1)
      if (after.at(-1) === '') after = after.slice(0, -1)
      at = findLines(lines, before, cursor, hunk.eof)
    }
    if (at < 0) invalid(`expected lines not found in ${operation.path}`)
    lines.splice(at, before.length, ...after)
    cursor = at + after.length
  }
  return lines.length ? `${lines.join('\n')}\n` : ''
}
