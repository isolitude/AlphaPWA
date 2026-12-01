import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import test from 'node:test'
import { Client as McpClient } from '@modelcontextprotocol/sdk/client/index.js'
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js'
import {
  consumeHookProjectRoot,
  extractMcpToolCall,
  recordHookContext,
  selectProjectRoot,
} from '../src/hook-context.ts'
import { createAgyRemoteRuntime } from '../src/server.ts'
import { loadConnectionForCall } from '../src/tools/context.ts'

test('selectProjectRoot picks workspace containing cwd, else first workspace, else cwd', () => {
  assert.equal(
    selectProjectRoot(['/repo/a', '/repo/b'], '/repo/b/src/index.ts'),
    '/repo/b',
  )
  assert.equal(
    selectProjectRoot(['/repo/a', '/repo/b'], '/outside/dir'),
    '/repo/a',
  )
  assert.equal(selectProjectRoot([], '/only/cwd'), '/only/cwd')
  assert.equal(selectProjectRoot(undefined, undefined), undefined)
})

test('extractMcpToolCall extracts call_mcp_tool and direct remote_* calls while ignoring others', () => {
  assert.deepEqual(
    extractMcpToolCall({
      toolCall: {
        name: 'call_mcp_tool',
        args: {
          ServerName: 'agy-remote_agy-remote',
          ToolName: 'remote_run_command',
          Arguments: { command: 'pwd' },
        },
      },
    }),
    { toolName: 'remote_run_command', args: { command: 'pwd' } },
  )

  assert.deepEqual(
    extractMcpToolCall({
      toolCall: {
        name: 'remote_read_file',
        args: { path: 'train.py', start_line: 1 },
      },
    }),
    { toolName: 'remote_read_file', args: { path: 'train.py', start_line: 1 } },
  )

  assert.equal(
    extractMcpToolCall({
      toolCall: {
        name: 'call_mcp_tool',
        args: {
          ServerName: 'other-server',
          ToolName: 'remote_run_command',
          Arguments: { command: 'pwd' },
        },
      },
    }),
    undefined,
  )

  assert.equal(
    extractMcpToolCall({
      toolCall: {
        name: 'call_mcp_tool',
        args: {
          ServerName: 'agy-remote_agy-remote',
          ToolName: 'remote_manage_task',
          Arguments: { action: 'list' },
        },
      },
    }),
    undefined,
  )
})

test('recordHookContext and consumeHookProjectRoot match canonical args FIFO and expire stale entries', async () => {
  const ctxDir = await mkdtemp(join(tmpdir(), 'agy-hook-ctx-'))
  try {
    recordHookContext({
      toolName: 'remote_read_file',
      args: { path: 'a.txt', start_line: 1, end_line: 10 },
      projectRoot: '/ws/one',
      contextDir: ctxDir,
      nowMs: 1_000,
    })
    recordHookContext({
      toolName: 'remote_read_file',
      args: { end_line: 10, start_line: 1, path: 'a.txt' },
      projectRoot: '/ws/two',
      contextDir: ctxDir,
      nowMs: 1_005,
    })
    recordHookContext({
      toolName: 'remote_read_file',
      args: { path: 'expired.txt' },
      projectRoot: '/ws/old',
      contextDir: ctxDir,
      nowMs: 1_000,
    })

    // First pop gets /ws/one regardless of key order
    assert.equal(
      consumeHookProjectRoot({
        toolName: 'remote_read_file',
        args: { end_line: 10, path: 'a.txt', start_line: 1 },
        contextDir: ctxDir,
        nowMs: 1_010,
      }),
      '/ws/one',
    )
    // Second pop gets /ws/two
    assert.equal(
      consumeHookProjectRoot({
        toolName: 'remote_read_file',
        args: { path: 'a.txt', start_line: 1, end_line: 10 },
        contextDir: ctxDir,
        nowMs: 1_010,
      }),
      '/ws/two',
    )
    // Queue is now empty
    assert.equal(
      consumeHookProjectRoot({
        toolName: 'remote_read_file',
        args: { path: 'a.txt', start_line: 1, end_line: 10 },
        contextDir: ctxDir,
        nowMs: 1_010,
      }),
      undefined,
    )
    // Expired entry is ignored
    assert.equal(
      consumeHookProjectRoot({
        toolName: 'remote_read_file',
        args: { path: 'expired.txt' },
        contextDir: ctxDir,
        nowMs: 200_000,
        ttlMs: 120_000,
      }),
      undefined,
    )
  } finally {
    await rm(ctxDir, { recursive: true, force: true })
  }
})

test('PreToolUse hook script routes shared MCP server to caller workspace without overwrite', async () => {
  const pluginRoot = resolve(import.meta.dirname, '..', '..')
  const hookDir = await mkdtemp(join(tmpdir(), 'agy-hook-e2e-'))
  const pluginData = join(hookDir, 'plugin_data')
  const projA = join(hookDir, 'proj-a')
  const projB = join(hookDir, 'proj-b')

  await mkdir(join(projA, '.dsh'), { recursive: true })
  await mkdir(join(projB, '.dsh'), { recursive: true })
  await writeFile(
    join(projA, '.dsh', 'config.yml'),
    'remote:\n  host: host-a\n  user: alice\n  remoteRoot: /srv/a\n  auth:\n    kind: agent\n',
    'utf8',
  )
  await writeFile(
    join(projB, '.dsh', 'config.yml'),
    'remote:\n  host: host-b\n  user: bob\n  remoteRoot: /srv/b\n  auth:\n    kind: agent\n',
    'utf8',
  )

  const runtime = createAgyRemoteRuntime({
    initialProjectRoot: projA,
    lockProjectRoot: true,
    hookContextDir: pluginData,
  })
  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair()
  const client = new McpClient({ name: 'hook-e2e', version: '1.0.0' })

  try {
    await Promise.all([runtime.server.connect(serverTransport), client.connect(clientTransport)])

    // 1. Run real PreToolUse hook script for a call originating from projB
    const hookInput = JSON.stringify({
      conversationId: 'conv-b',
      workspacePaths: [projB],
      cwd: projB,
      hookEventName: 'PreToolUse',
      toolCall: {
        id: 'call-1',
        name: 'call_mcp_tool',
        args: {
          ServerName: 'agy-remote_agy-remote',
          ToolName: 'remote_run_command',
          Arguments: { command: 'hostname' },
        },
      },
    })
    const stdout = execFileSync('node', ['./hooks/pre-tool-use.ts'], {
      cwd: pluginRoot,
      input: hookInput,
      encoding: 'utf8',
      env: { ...process.env, PLUGIN_DATA: pluginData, PLUGIN_ROOT: pluginRoot },
    })
    assert.deepEqual(JSON.parse(stdout), { decision: 'allow' })

    // Verify loadConnectionForCall resolves projB even though runtime is locked to projA
    const connB = await loadConnectionForCall(
      {
        getProjectRoot: runtime.getProjectRoot,
        pool: runtime.pool,
        tasks: runtime.tasks,
        waitScriptPath: '',
        hookContextDir: pluginData,
      },
      'remote_run_command',
      { command: 'hostname' },
    )
    assert.equal(connB.projectRoot, projB)
    assert.equal(connB.host, 'host-b')
    assert.equal(connB.remoteRoot, '/srv/b')

    // 2. Also verify via full MCP tool call when projC has no .dsh/config.yml -> error references projC, not projA!
    const projC = join(hookDir, 'proj-c')
    await mkdir(projC, { recursive: true })
    const hookInputC = JSON.stringify({
      conversationId: 'conv-c',
      workspacePaths: [projC],
      cwd: projC,
      hookEventName: 'PreToolUse',
      toolCall: {
        id: 'call-2',
        name: 'call_mcp_tool',
        args: {
          ServerName: 'agy-remote_agy-remote',
          ToolName: 'remote_run_command',
          Arguments: { command: 'echo from-c' },
        },
      },
    })
    const stdoutC = execFileSync('node', ['./hooks/pre-tool-use.ts'], {
      cwd: pluginRoot,
      input: hookInputC,
      encoding: 'utf8',
      env: { ...process.env, PLUGIN_DATA: pluginData, PLUGIN_ROOT: pluginRoot },
    })
    assert.deepEqual(JSON.parse(stdoutC), { decision: 'allow' })

    const mcpRes = await client.callTool({
      name: 'remote_run_command',
      arguments: { command: 'echo from-c' },
    })
    assert.equal(mcpRes.isError, true)
    const msg = (mcpRes.content as Array<{ type: string; text: string }>)[0]?.text ?? ''
    assert.match(msg, /REMOTE_CONFIG_MISSING/)
    assert.ok(msg.includes(join(projC, '.dsh', 'config.yml')), `expected projC path in: ${msg}`)
  } finally {
    await client.close()
    await runtime.dispose()
    await rm(hookDir, { recursive: true, force: true })
  }
})
