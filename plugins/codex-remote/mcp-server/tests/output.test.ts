import assert from 'node:assert/strict'
import test from 'node:test'
import { StreamTail } from '../src/ssh-pool.ts'

test('output retention is bounded even when one SSH chunk exceeds the cap', () => {
  const output = new StreamTail(16)
  output.push(Buffer.from('small'))
  output.push(Buffer.from('x'.repeat(100)))
  assert.equal(output.total, 105)
  assert.deepEqual(output.readFrom(0), { text: 'x'.repeat(16), nextOffset: 105, lossy: true })
  output.push(Buffer.from('end'))
  assert.equal(output.readFrom(105).text, 'end')
})
