import assert from 'node:assert/strict'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { connectionPoolKey, loadRemoteConnection } from '../src/config.ts'
import { RemoteError, resolveLocalPath, resolveRemotePath } from '../src/errors.ts'
import {
  fingerprintSha256Base64,
  knownHostsPathForProject,
  readKnownHostsStore,
  verifyOrTrustHostKey,
} from '../src/known-hosts.ts'

async function withTempDir(fn: (dir: string) => Promise<void>): Promise<void> {
  const dir = await mkdtemp(join(tmpdir(), 'codex-remote-test-'))
  try {
    await fn(dir)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
}

test('loadRemoteConnection: strict project root binding (never walks up or down)', async () => {
  await withTempDir(async (root) => {
    const parentDsh = join(root, '.dsh')
    const project = join(root, 'projects', 'analysis-a')
    const child = join(project, 'sub')
    await mkdir(parentDsh, { recursive: true })
    await mkdir(join(child, '.dsh'), { recursive: true })

    // Put configs in parent and child, but NOT in `project` itself.
    const sampleYml = `remote:\n  host: 10.0.0.1\n  user: alice\n  remoteRoot: /work\n`
    await writeFile(join(parentDsh, 'config.yml'), sampleYml, 'utf8')
    await writeFile(join(child, '.dsh', 'config.yml'), sampleYml, 'utf8')

    await assert.rejects(
      () => loadRemoteConnection(project),
      (err: unknown) => err instanceof RemoteError && err.code === 'REMOTE_CONFIG_MISSING',
    )

    // Now create `<project>/.dsh/config.yml` and verify live loading works immediately.
    await mkdir(join(project, '.dsh'), { recursive: true })
    await writeFile(
      join(project, '.dsh', 'config.yml'),
      `remote:\n  host: 10.0.0.2\n  port: 2222\n  user: bob\n  remoteRoot: /scratch/bob\n`,
      'utf8',
    )

    const conn1 = await loadRemoteConnection(project)
    assert.equal(conn1.host, '10.0.0.2')
    assert.equal(conn1.port, 2222)
    assert.equal(conn1.user, 'bob')
    assert.equal(conn1.remoteRoot, '/scratch/bob')
    assert.equal(conn1.hostKeyFingerprint, undefined)
    assert.deepEqual(conn1.auth, {
      kind: 'key',
      keyPath: join(project, '.dsh', 'secrets', 'id_ed25519'),
    })

    // Live reload: editing config changes resolved connection and pool key.
    await writeFile(
      join(project, '.dsh', 'config.yml'),
      `remote:\n  host: 10.0.0.3\n  user: bob\n  remoteRoot: /scratch/bob\n`,
      'utf8',
    )
    const conn2 = await loadRemoteConnection(project)
    assert.equal(conn2.host, '10.0.0.3')
    assert.notEqual(connectionPoolKey(conn1), connectionPoolKey(conn2))
  })
})

test('loadRemoteConnection: rejects password and passwordRef auth', async () => {
  await withTempDir(async (project) => {
    await mkdir(join(project, '.dsh'), { recursive: true })
    await writeFile(
      join(project, '.dsh', 'config.yml'),
      `remote:\n  host: h1\n  user: u1\n  remoteRoot: /w\n  auth:\n    kind: password\n    passwordRef: SECRET_PW\n`,
      'utf8',
    )

    await assert.rejects(
      () => loadRemoteConnection(project),
      (err: unknown) => err instanceof RemoteError && err.code === 'REMOTE_AUTH_UNSUPPORTED',
    )
  })
})

test('verifyOrTrustHostKey: TOFU auto-pins on first use and aborts on mismatch without mutating', async () => {
  await withTempDir(async (project) => {
    const knownHostsPath = knownHostsPathForProject(project)
    const keyA = Buffer.from('ssh-ed25519-mock-host-key-A')
    const keyB = Buffer.from('ssh-ed25519-mock-host-key-B')
    const fpA = fingerprintSha256Base64(keyA)

    // 1. First connection without configured fingerprint -> newly_trusted & persisted.
    const first = verifyOrTrustHostKey({
      host: 'gpu-1',
      port: 22,
      role: 'target',
      keyBuffer: keyA,
      knownHostsPath,
    })
    assert.equal(first.status, 'newly_trusted')
    assert.equal(first.fingerprint, fpA)

    const store = readKnownHostsStore(knownHostsPath)
    assert.equal(store.hosts['gpu-1:22']?.fingerprint, fpA)

    // 2. Subsequent connection with same key -> verified_tofu.
    const second = verifyOrTrustHostKey({
      host: 'gpu-1',
      port: 22,
      role: 'target',
      keyBuffer: keyA,
      knownHostsPath,
    })
    assert.equal(second.status, 'verified_tofu')

    // 3. Subsequent connection with different key -> immediate mismatch abort & original preserved.
    assert.throws(
      () =>
        verifyOrTrustHostKey({
          host: 'gpu-1',
          port: 22,
          role: 'target',
          keyBuffer: keyB,
          knownHostsPath,
        }),
      (err: unknown) =>
        err instanceof RemoteError &&
        err.code === 'REMOTE_HOST_KEY_MISMATCH' &&
        err.message.includes('HOST KEY CHANGED'),
    )
    const rawAfter = await readFile(knownHostsPath, 'utf8')
    assert.match(rawAfter, new RegExp(fpA.replace(/[+/=]/g, '\\$&')))

    // 4. Explicit pinned fingerprint overrides TOFU and fails if mismatched.
    const pinnedOk = verifyOrTrustHostKey({
      host: 'gpu-1',
      port: 22,
      role: 'target',
      keyBuffer: keyB,
      configuredFingerprint: fingerprintSha256Base64(keyB),
      knownHostsPath,
    })
    assert.equal(pinnedOk.status, 'pinned')

    assert.throws(
      () =>
        verifyOrTrustHostKey({
          host: 'gpu-1',
          port: 22,
          role: 'target',
          keyBuffer: keyA,
          configuredFingerprint: fingerprintSha256Base64(keyB),
          knownHostsPath,
        }),
      (err: unknown) => err instanceof RemoteError && err.code === 'REMOTE_HOST_KEY_MISMATCH',
    )
  })
})

test('path resolution prevents workspace and remoteRoot escapes', () => {
  assert.equal(resolveRemotePath('/data/work', 'run/fit.py'), '/data/work/run/fit.py')
  assert.equal(resolveRemotePath('/data/work', '/data/work/out.txt'), '/data/work/out.txt')
  assert.throws(() => resolveRemotePath('/data/work', '../secret'), /escapes remoteRoot/)
  assert.throws(() => resolveRemotePath('/data/work', '/data/work-other/x'), /escapes remoteRoot/)

  assert.equal(resolveLocalPath('/tmp/proj', 'scripts/run.py'), '/tmp/proj/scripts/run.py')
  assert.throws(() => resolveLocalPath('/tmp/proj', '../outside.txt'), /escapes project root/)
  assert.throws(() => resolveLocalPath('/tmp/proj', '/tmp/proj-other/x'), /escapes project root/)
})
