import assert from 'node:assert/strict'
import test from 'node:test'
import { parsePatch, updateText } from '../src/patch.ts'

function update(patch: string, text: string): string {
  const op = parsePatch(`*** Begin Patch\n*** Update File: file.txt\n${patch}\n*** End Patch`)[0]!
  assert.equal(op.kind, 'update')
  return updateText(text, op as Extract<typeof op, { kind: 'update' }>)
}

test('Codex hunks: headings, sequential contexts, EOF anchors and trailing whitespace', () => {
  assert.equal(update('@@ class A\n-x\n+y\n@@ class B\n-x\n+z', 'class A\nx\nclass B\nx\n'), 'class A\ny\nclass B\nz\n')
  assert.equal(update('@@\n-x\n+last\n*** End of File', 'x\nx\n'), 'x\nlast\n')
  assert.equal(update('@@\n a\n-b\n+B', 'a   \nb\n'), 'a\nB\n')
  assert.equal(update('@@\n+end\n*** End of File', 'a\n'), 'a\nend\n')
  assert.equal(update('@@\n-before\n+after', 'before'), 'after\n')
  assert.equal(update('@@\n-only', 'only\n'), '')
  assert.equal(update('@@\n+last', 'first\n'), 'first\nlast\n')
})

test('patch grammar rejects malformed operations and missing contexts', () => {
  for (const patch of [
    '', '*** Begin Patch\n*** End Patch',
    '*** Begin Patch\n*** Add File: x\nplain\n*** End Patch',
    '*** Begin Patch\n*** Update File: x\n@@\n*** End Patch',
  ]) assert.throws(() => parsePatch(patch), /Invalid patch/)
  assert.throws(() => update('@@\n-missing\n+changed', 'original\n'), /expected lines not found/)
})
