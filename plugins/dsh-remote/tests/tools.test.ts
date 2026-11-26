/**
 * Tool registration and dispatch over a fake provider: the six tools register
 * against the composed services, resolve the session's project config, and
 * report a missing configuration by naming the one file they read.
 */

import assert from 'node:assert/strict'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { Context } from '@deepseek-ai/cordis'
import type { Session } from '@deepseek-ai/dsh-session'
import type { ToolDefinition, ToolRunContext } from '@deepseek-ai/dsh-tools'
import { apply, REMOTE_TOOLS_PROMPT_ORDER } from '../src/tools/index.ts'
import type { RemoteConnection } from '../src/executor.ts'

const REMOTE_YAML = `remote:
  host: gpu
  user: phys
  remoteRoot: /data/phys
  auth:
    kind: agent
`

/** The registered tools plus the calls the fake provider received. */
interface Harness {
  readonly ctx: Context
  readonly tools: Map<string, ToolDefinition>
  readonly promptSections: Array<{ name: string; order: number; text: string }>
  readonly runs: Array<{ connection: RemoteConnection; command: string; cwd: string }>
}

/**
 * Compose the tools plugin over the minimum services it injects.
 * @param withProvider - whether `ctx.remote` resolves to a recording fake.
 * @returns the harness with every registered definition.
 */
function harness(withProvider = true): Harness {
  const tools = new Map<string, ToolDefinition>()
  const promptSections: Array<{ name: string; order: number; text: string }> = []
  const runs: Harness['runs'] = []
  const ctx = {
    tools: {
      register: (definition: ToolDefinition) => {
        tools.set(definition.name, definition)
        return () => { tools.delete(definition.name) }
      },
    },
    systemPrompt: {
      section: (section: { name: string; order: number; text: string }) => {
        promptSections.push(section)
        return () => {}
      },
    },
    remote: {
      run: async (connection: RemoteConnection, request: { command: string; cwd: string }) => {
        runs.push({ connection, command: request.command, cwd: request.cwd })
        return { exitCode: 0, signal: null, stdout: 'remote ok\n', stderr: '', timedOut: false }
      },
    },
    get: (name: string) => (withProvider && name === 'jobs' ? undefined : undefined),
  } as unknown as Context
  apply(ctx, {})
  return { ctx, tools, promptSections, runs }
}

/** The execution context a tool body receives for one call. */
function execution(session: Session): ToolRunContext {
  return {
    agent: { id: 'agent-1', session },
    signal: new AbortController().signal,
    callId: 'call-1',
  } as unknown as ToolRunContext
}

/** A session whose cwd is `cwd`. */
function sessionAt(cwd: string | undefined): Session {
  return { header: cwd === undefined ? {} : { cwd } } as unknown as Session
}

async function withProject(run: (project: string) => Promise<void>): Promise<void> {
  const project = await mkdtemp(join(tmpdir(), 'dsh-remote-tools-'))
  try {
    await run(project)
  } finally {
    await rm(project, { recursive: true, force: true })
  }
}

test('the six remote tools register and contribute one prompt section', () => {
  const h = harness()
  assert.deepEqual([...h.tools.keys()].sort(), [
    'remote_edit', 'remote_exec', 'remote_pull', 'remote_push', 'remote_read', 'remote_write',
  ])
  assert.equal(h.promptSections.length, 1)
  assert.equal(h.promptSections[0]?.name, 'tool:remote')
  assert.equal(h.promptSections[0]?.order, REMOTE_TOOLS_PROMPT_ORDER)
  assert.match(h.promptSections[0]?.text ?? '', /<session cwd>\/\.dsh\/config\.yml only/)
  assert.match(h.promptSections[0]?.text ?? '', /known_hosts\.json/)
})

test('remote_exec forwards the configured connection and the default remote root', async () => {
  await withProject(async (project) => {
    await mkdir(join(project, '.dsh'), { recursive: true })
    await writeFile(join(project, '.dsh', 'config.yml'), REMOTE_YAML)
    const h = harness()
    const exec = h.tools.get('remote_exec')
    assert.ok(exec !== undefined)
    const value = await exec.execute({ command: 'hostname' }, execution(sessionAt(project))) as {
      kind: string
      exit_code: number
      stdout: string
    }
    assert.equal(value.kind, 'result')
    assert.equal(value.exit_code, 0)
    assert.equal(value.stdout, 'remote ok\n')
    assert.equal(h.runs.length, 1)
    assert.equal(h.runs[0]?.connection.host, 'gpu')
    assert.equal(h.runs[0]?.connection.knownHostsPath, join(project, '.dsh', 'known_hosts.json'))
    assert.equal(h.runs[0]?.cwd, '/data/phys')
  })
})

test('a project without the config file gets an error naming that exact path', async () => {
  await withProject(async (project) => {
    const h = harness()
    const exec = h.tools.get('remote_exec')
    assert.ok(exec !== undefined)
    await assert.rejects(
      exec.execute({ command: 'hostname' }, execution(sessionAt(project))),
      (error: unknown) => {
        assert.equal((error as { code?: string }).code, 'REMOTE_CONNECT_FAILED')
        const message = (error as Error).message
        assert.ok(message.includes(join(project, '.dsh', 'config.yml')), message)
        assert.match(message, /parent and child directories are not searched/)
        return true
      },
    )
    assert.equal(h.runs.length, 0)
  })
})

test('a session without a cwd reports the generic configuration path', async () => {
  const h = harness()
  const exec = h.tools.get('remote_exec')
  assert.ok(exec !== undefined)
  await assert.rejects(
    exec.execute({ command: 'hostname' }, execution(sessionAt(undefined))),
    /<session cwd>\/\.dsh\/config\.yml/,
  )
})

test('remote_exec does not advertise a background mode without a job registry', () => {
  const h = harness()
  const exec = h.tools.get('remote_exec')
  assert.ok(exec !== undefined)
  assert.equal('run_in_background' in exec.parameters, false)
})
