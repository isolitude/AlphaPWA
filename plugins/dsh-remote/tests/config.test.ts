/**
 * Configuration resolution: exactly `<session cwd>/.dsh/config.yml` is read, a
 * parent's file is invisible, and the materialized connection names the project's
 * own known-hosts store.
 */

import assert from 'node:assert/strict'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { Context } from '@deepseek-ai/cordis'
import type { Session } from '@deepseek-ai/dsh-session'
import {
  configPathOf,
  knownHostsPathOf,
  loadRemoteConnection,
  projectDirOf,
} from '../src/tools/config.ts'

/** The smallest `remote:` block that materializes. */
const REMOTE_YAML = `remote:
  host: gpu-node-1
  port: 2222
  user: phys
  remoteRoot: /data/phys
  auth:
    kind: key
    keyPath: ~/.ssh/id_ed25519
`

/** A context with no credentials service: these configs never reference one. */
const ctx = {
  get: () => undefined,
} as unknown as Context

/** A session header carrying just the cwd the loader reads. */
function sessionAt(cwd: string): Session {
  return { header: { cwd } } as unknown as Session
}

async function withTree(run: (root: string) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), 'dsh-remote-config-'))
  try {
    await run(root)
  } finally {
    await rm(root, { recursive: true, force: true })
  }
}

test('the loader reads the config beside the session cwd', async () => {
  await withTree(async (root) => {
    const project = join(root, 'analysis')
    await mkdir(join(project, '.dsh'), { recursive: true })
    await writeFile(join(project, '.dsh', 'config.yml'), REMOTE_YAML)
    const connection = await loadRemoteConnection(ctx, sessionAt(project))
    assert.ok(connection !== undefined)
    assert.equal(connection.id, project)
    assert.equal(connection.host, 'gpu-node-1')
    assert.equal(connection.port, 2222)
    assert.equal(connection.user, 'phys')
    assert.equal(connection.remoteRoot, '/data/phys')
    assert.equal(connection.connectTimeoutMs, 15_000)
    assert.equal(connection.maxTransferBytes, 256 * 1024 * 1024)
    assert.equal(connection.knownHostsPath, join(project, '.dsh', 'known_hosts.json'))
    assert.equal(connection.hostKeyFingerprint, undefined)
  })
})

test('a parent configuration is never inherited', async () => {
  await withTree(async (root) => {
    await mkdir(join(root, '.dsh'), { recursive: true })
    await writeFile(join(root, '.dsh', 'config.yml'), REMOTE_YAML)
    const child = join(root, 'analysis', 'nested')
    await mkdir(child, { recursive: true })
    assert.equal(await loadRemoteConnection(ctx, sessionAt(child)), undefined)
  })
})

test('a child configuration is never picked up from the project directory', async () => {
  await withTree(async (root) => {
    const child = join(root, 'analysis', 'kk_dis')
    await mkdir(join(child, '.dsh'), { recursive: true })
    await writeFile(join(child, '.dsh', 'config.yml'), REMOTE_YAML)
    assert.equal(await loadRemoteConnection(ctx, sessionAt(root)), undefined)
  })
})

test('a session without a cwd has no remote configuration', async () => {
  assert.equal(await loadRemoteConnection(ctx, { header: {} } as unknown as Session), undefined)
})

test('a config file without a remote block leaves the tools unconfigured', async () => {
  await withTree(async (root) => {
    await mkdir(join(root, '.dsh'), { recursive: true })
    await writeFile(join(root, '.dsh', 'config.yml'), 'other: value\n')
    assert.equal(await loadRemoteConnection(ctx, sessionAt(root)), undefined)
  })
})

test('a pinned fingerprint is carried through unchanged', async () => {
  await withTree(async (root) => {
    await mkdir(join(root, '.dsh'), { recursive: true })
    await writeFile(join(root, '.dsh', 'config.yml'), `${REMOTE_YAML}  hostKeyFingerprint: SHA256:abc=\n`)
    const connection = await loadRemoteConnection(ctx, sessionAt(root))
    assert.equal(connection?.hostKeyFingerprint, 'SHA256:abc=')
  })
})

test('a proxyJump block becomes a hop with its own pin', async () => {
  await withTree(async (root) => {
    await mkdir(join(root, '.dsh'), { recursive: true })
    await writeFile(join(root, '.dsh', 'config.yml'), `${REMOTE_YAML}  proxyJump:
    host: bastion.example.com
    port: 22
    user: root
    auth:
      kind: agent
    hostKeyFingerprint: jump=
`)
    const connection = await loadRemoteConnection(ctx, sessionAt(root))
    assert.deepEqual(connection?.proxyJump, {
      host: 'bastion.example.com',
      port: 22,
      user: 'root',
      auth: { kind: 'agent' },
      hostKeyFingerprint: 'jump=',
    })
  })
})

test('a missing host is a loud configuration failure', async () => {
  await withTree(async (root) => {
    await mkdir(join(root, '.dsh'), { recursive: true })
    await writeFile(join(root, '.dsh', 'config.yml'), 'remote:\n  user: phys\n  remoteRoot: /d\n')
    await assert.rejects(loadRemoteConnection(ctx, sessionAt(root)), {
      code: 'REMOTE_CONNECT_FAILED',
      message: /'remote.host' must be a non-empty string/,
    })
  })
})

test('unparsable YAML names the one file it read', async () => {
  await withTree(async (root) => {
    await mkdir(join(root, '.dsh'), { recursive: true })
    await writeFile(join(root, '.dsh', 'config.yml'), 'remote: [\n')
    await assert.rejects(loadRemoteConnection(ctx, sessionAt(root)), {
      code: 'REMOTE_CONNECT_FAILED',
      message: new RegExp(`cannot parse '.*config\\.yml'`),
    })
  })
})

test('the derived paths all sit under one project directory', () => {
  assert.equal(projectDirOf('/work/project'), '/work/project')
  assert.equal(configPathOf('/work/project'), join('/work/project', '.dsh', 'config.yml'))
  assert.equal(knownHostsPathOf('/work/project'), join('/work/project', '.dsh', 'known_hosts.json'))
})
