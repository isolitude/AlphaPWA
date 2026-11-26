/**
 * Host-key trust: an explicit pin is authoritative, an absent one records the
 * first key seen, and a changed key fails without touching the store.
 */

import assert from 'node:assert/strict'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import {
  fingerprintSha256Base64,
  normalizeFingerprint,
  readKnownHostsStore,
  verifyOrTrustHostKey,
} from '../src/known-hosts.ts'

/** A distinguishable fake host key. */
function key(seed: string): Buffer {
  return Buffer.from(`host-key:${seed}`)
}

async function withStore(run: (dir: string, store: string) => Promise<void>): Promise<void> {
  const dir = await mkdtemp(join(tmpdir(), 'dsh-remote-known-hosts-'))
  try {
    await run(dir, join(dir, '.dsh', 'known_hosts.json'))
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
}

test('an absent store records the first key and reports it as newly trusted', async () => {
  await withStore(async (_dir, store) => {
    const outcome = verifyOrTrustHostKey({
      host: 'gpu', port: 22, role: 'target', keyBuffer: key('a'), knownHostsPath: store,
    })
    assert.equal(outcome.status, 'newly_trusted')
    assert.equal(outcome.fingerprint, fingerprintSha256Base64(key('a')))
    const written = readKnownHostsStore(store)
    assert.equal(written.hosts['gpu:22']?.fingerprint, fingerprintSha256Base64(key('a')))
    assert.notEqual(written.hosts['gpu:22']?.firstSeenAt, '')
  })
})

test('a recorded key is verified without rewriting the store', async () => {
  await withStore(async (_dir, store) => {
    verifyOrTrustHostKey({ host: 'gpu', port: 22, role: 'target', keyBuffer: key('a'), knownHostsPath: store })
    const before = await readFile(store, 'utf8')
    const outcome = verifyOrTrustHostKey({
      host: 'gpu', port: 22, role: 'target', keyBuffer: key('a'), knownHostsPath: store,
    })
    assert.equal(outcome.status, 'verified_tofu')
    assert.equal(await readFile(store, 'utf8'), before)
  })
})

test('a changed key is refused and leaves the recorded entry untouched', async () => {
  await withStore(async (_dir, store) => {
    verifyOrTrustHostKey({ host: 'gpu', port: 22, role: 'target', keyBuffer: key('a'), knownHostsPath: store })
    const before = await readFile(store, 'utf8')
    assert.throws(
      () => verifyOrTrustHostKey({
        host: 'gpu', port: 22, role: 'target', keyBuffer: key('b'), knownHostsPath: store,
      }),
      { code: 'REMOTE_HOST_KEY_MISMATCH', message: /host key CHANGED for target 'gpu:22'/ },
    )
    assert.equal(await readFile(store, 'utf8'), before)
  })
})

test('a configured pin is enforced and never recorded', async () => {
  await withStore(async (_dir, store) => {
    const pinned = fingerprintSha256Base64(key('a'))
    const outcome = verifyOrTrustHostKey({
      host: 'gpu', port: 22, role: 'target', keyBuffer: key('a'), configuredFingerprint: pinned, knownHostsPath: store,
    })
    assert.equal(outcome.status, 'pinned')
    await assert.rejects(readFile(store, 'utf8'), { code: 'ENOENT' })
  })
})

test('a configured pin outranks a stale recorded entry', async () => {
  await withStore(async (_dir, store) => {
    verifyOrTrustHostKey({ host: 'gpu', port: 22, role: 'target', keyBuffer: key('a'), knownHostsPath: store })
    const outcome = verifyOrTrustHostKey({
      host: 'gpu', port: 22, role: 'target', keyBuffer: key('b'), configuredFingerprint: fingerprintSha256Base64(key('b')), knownHostsPath: store,
    })
    assert.equal(outcome.status, 'pinned')
    assert.equal(readKnownHostsStore(store).hosts['gpu:22']?.fingerprint, fingerprintSha256Base64(key('a')))
  })
})

test('a configured pin rejects a different key', async () => {
  await withStore(async (_dir, store) => {
    assert.throws(
      () => verifyOrTrustHostKey({
        host: 'gpu', port: 22, role: 'target', keyBuffer: key('b'), configuredFingerprint: fingerprintSha256Base64(key('a')), knownHostsPath: store,
      }),
      { code: 'REMOTE_HOST_KEY_MISMATCH', message: /pins/ },
    )
  })
})

test('the proxyJump hop is recorded under its own host and port', async () => {
  await withStore(async (_dir, store) => {
    verifyOrTrustHostKey({ host: 'bastion', port: 2222, role: 'proxyJump', keyBuffer: key('j'), knownHostsPath: store })
    const written = readKnownHostsStore(store)
    assert.deepEqual(Object.keys(written.hosts), ['bastion:2222'])
  })
})

test('a fingerprint copied from ssh-keygen is accepted with its SHA256 prefix', async () => {
  await withStore(async (_dir, store) => {
    const pinned = fingerprintSha256Base64(key('a'))
    const outcome = verifyOrTrustHostKey({
      host: 'gpu', port: 22, role: 'target', keyBuffer: key('a'), configuredFingerprint: `SHA256:${pinned}`, knownHostsPath: store,
    })
    assert.equal(outcome.status, 'pinned')
    assert.equal(normalizeFingerprint(` SHA256:${pinned} `), pinned)
  })
})

test('a corrupt store is a refusal, not an empty (trust-all) store', async () => {
  await withStore(async (_dir, store) => {
    const { mkdir } = await import('node:fs/promises')
    const { dirname } = await import('node:path')
    await mkdir(dirname(store), { recursive: true })
    await writeFile(store, 'not json')
    assert.throws(
      () => verifyOrTrustHostKey({ host: 'gpu', port: 22, role: 'target', keyBuffer: key('a'), knownHostsPath: store }),
      { code: 'REMOTE_HOST_KEY_MISMATCH', message: /corrupted known-hosts file/ },
    )
  })
})

test('a store without a hosts object is a refusal', async () => {
  await withStore(async (_dir, store) => {
    const { mkdir } = await import('node:fs/promises')
    const { dirname } = await import('node:path')
    await mkdir(dirname(store), { recursive: true })
    await writeFile(store, '{"version":1}')
    assert.throws(
      () => verifyOrTrustHostKey({ host: 'gpu', port: 22, role: 'target', keyBuffer: key('a'), knownHostsPath: store }),
      { code: 'REMOTE_HOST_KEY_MISMATCH', message: /invalid known-hosts file/ },
    )
  })
})
