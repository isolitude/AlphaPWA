import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { chmod, mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import test from 'node:test'
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js'
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js'
import ssh2 from 'ssh2'
import type { ExecResult } from '../src/tasks.ts'
import { createCodexRemoteRuntime } from '../src/server.ts'
import { startMockSshServer } from './mock-ssh.ts'
import type { MockFaults } from './mock-ssh.ts'

function textOf(result: Awaited<ReturnType<Client['callTool']>>): string {
  return (result.content as Array<{ type: string; text?: string }>).map((c) => c.text ?? '').join('\n')
}

test('MCP tools execute against a real SSH2/SFTP connection', { timeout: 30000 }, async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'codex-remote-e2e-'))
  const project = join(root, 'project')
  const remote = join(root, 'remote')
  await mkdir(join(project, '.dsh', 'secrets'), { recursive: true })
  await mkdir(join(remote, 'sub'), { recursive: true })
  const hostKey = ssh2.utils.generateKeyPairSync('ed25519')
  const userKey = ssh2.utils.generateKeyPairSync('ed25519')
  await writeFile(join(project, '.dsh', 'secrets', 'id_ed25519'), userKey.private)
  const faults: MockFaults = {}
  const ssh = await startMockSshServer(hostKey.private, userKey.public, remote, faults)
  const config = join(project, '.dsh', 'config.yml')
  await writeFile(config, `remote:\n  host: 127.0.0.1\n  port: ${ssh.port}\n  user: tester\n  remoteRoot: ${remote}\n`)
  const runtime = createCodexRemoteRuntime({ projectRoot: project, poolOptions: { graceMs: 100 } })
  await runtime.tasks.startWaitServer()
  const [clientSide, serverSide] = InMemoryTransport.createLinkedPair()
  const client = new Client({ name: 'test', version: '1' })
  await Promise.all([client.connect(clientSide), runtime.server.connect(serverSide)])
  const call = async (name: string, args: Record<string, unknown>) => {
    const result = await client.callTool({ name, arguments: args })
    assert.notEqual(result.isError, true, textOf(result))
    return result
  }
  const exec = async (args: Record<string, unknown>) => (await call('remote_exec_command', { login: false, ...args })).structuredContent as {
    output: string; exit_code?: number | null; session_id?: number; wait_command?: string; original_token_count?: number
  }
  try {
    await t.test('exec_command options, EOF, stderr, status, token budget and host key pinning', async () => {
      const result = await exec({ cmd: 'pwd; echo hello; echo problem >&2; exit 7', workdir: 'sub', shell: '/bin/sh' })
      assert.equal(result.exit_code, 7)
      assert.equal(result.session_id, undefined)
      assert.match(result.output, new RegExp(`${remote}/sub`))
      assert.match(result.output, /hello/)
      assert.match(result.output, /problem/)
      assert.doesNotMatch(result.output, /__CODEX_REMOTE_PGID__/)
      const eof = await exec({ cmd: 'cat; echo eof' })
      assert.match(eof.output, /eof/)
      assert.equal((await exec({ cmd: 'printf %s "$(seq 1 100)"', max_output_tokens: 4 })).original_token_count! > 4, true)
      const known = JSON.parse(await readFile(join(project, '.dsh', 'known_hosts.json'), 'utf8'))
      assert.ok(known.hosts[`127.0.0.1:${ssh.port}`])
    })

    await t.test('yield does not kill; write_stdin returns only new output and terminal exit status', async () => {
      const started = await exec({ cmd: 'printf first; sleep 0.3; printf second; exit 3', yield_time_ms: 100 })
      assert.ok(started.session_id)
      const done = (await call('remote_write_stdin', { session_id: started.session_id, chars: '', yield_time_ms: 2000 })).structuredContent as unknown as ExecResult
      assert.equal(done.exit_code, 3)
      assert.equal(done.session_id, undefined)
      assert.equal(started.output + done.output, 'firstsecond')
      const again = await client.callTool({ name: 'remote_write_stdin', arguments: { session_id: started.session_id } })
      assert.equal(again.isError, true)
      const nonTty = await exec({ cmd: 'sleep 0.3', yield_time_ms: 1 })
      const input = await client.callTool({ name: 'remote_write_stdin', arguments: { session_id: nonTty.session_id, chars: 'hello' } })
      assert.equal(input.isError, true)
      assert.match(textOf(input), /tty: true/)
      await call('remote_write_stdin', { session_id: nonTty.session_id, yield_time_ms: 1000 })
    })

    await t.test('PTY requests keep stdin open for interactive input and Ctrl-C', async () => {
      const started = await exec({ cmd: 'read -r answer; echo "answer=$answer"', tty: true, yield_time_ms: 20 })
      assert.ok(started.session_id)
      const done = (await call('remote_write_stdin', { session_id: started.session_id, chars: 'world\n', yield_time_ms: 2000 })).structuredContent as unknown as ExecResult
      assert.equal(done.exit_code, 0)
      assert.match(String(done.output), /answer=world/)
      const cancel = await exec({ cmd: 'sleep 20', tty: true, yield_time_ms: 100 })
      const stopped = (await call('remote_write_stdin', { session_id: cancel.session_id, chars: '\u0003', yield_time_ms: 2000 })).structuredContent as unknown as ExecResult
      assert.equal(stopped.session_id, undefined)
    })

    await t.test('completion bridge waits in a child process without consuming remote output', async () => {
      const started = await exec({ cmd: 'sleep 0.4; echo job-done; exit 9', yield_time_ms: 1 })
      assert.ok(started.wait_command)
      const bridge = await new Promise<{ code: number | null; output: string }>((resolveDone, reject) => {
        const child = spawn('/bin/sh', ['-c', started.wait_command!])
        let output = ''
        child.stdout.on('data', (chunk) => { output += chunk.toString() })
        child.stderr.on('data', (chunk) => { output += chunk.toString() })
        child.on('error', reject)
        child.on('close', (code) => { resolveDone({ code, output }) })
      })
      assert.equal(bridge.code, 0, bridge.output)
      assert.equal(JSON.parse(bridge.output).exit_code, 9)
      const done = (await call('remote_write_stdin', { session_id: started.session_id, yield_time_ms: 0 })).structuredContent as unknown as ExecResult
      assert.match(String(done.output), /job-done/)
      assert.equal(done.exit_code, 9)
    })

    await t.test('apply_patch adds, updates, moves, deletes and preserves executable mode', async () => {
      await call('remote_apply_patch', { patch: '*** Begin Patch\n*** Add File: nested/a.txt\n+alpha\n+beta\n*** Add File: delete.txt\n+delete\n*** End Patch' })
      await chmod(join(remote, 'nested/a.txt'), 0o755)
      await call('remote_apply_patch', { patch: '*** Begin Patch\n*** Update File: nested/a.txt\n*** Move to: moved/a.txt\n@@\n alpha\n-beta\n+BETA\n*** Delete File: delete.txt\n*** End Patch' })
      assert.equal(await readFile(join(remote, 'moved/a.txt'), 'utf8'), 'alpha\nBETA\n')
      assert.equal((await stat(join(remote, 'moved/a.txt'))).mode & 0o777, 0o755)
      await assert.rejects(stat(join(remote, 'nested/a.txt')), { code: 'ENOENT' })
      await assert.rejects(stat(join(remote, 'delete.txt')), { code: 'ENOENT' })
      const invalid = await client.callTool({ name: 'remote_apply_patch', arguments: { patch: '*** Begin Patch\n*** Add File: untouched.txt\n+should-not-exist\n*** Update File: moved/a.txt\n@@\n-missing\n+oops\n*** End Patch' } })
      assert.equal(invalid.isError, true)
      await assert.rejects(stat(join(remote, 'untouched.txt')), { code: 'ENOENT' })
      const escape = await client.callTool({ name: 'remote_apply_patch', arguments: { patch: '*** Begin Patch\n*** Add File: ../escape.txt\n+x\n*** End Patch' } })
      assert.equal(escape.isError, true)
    })

    await t.test('SFTP transfers preserve bytes and refuse accidental overwrites', async () => {
      const bytes = Buffer.from([0, 1, 255, 127])
      await writeFile(join(project, 'data.bin'), bytes)
      await call('remote_push', { local_path: 'data.bin', remote_path: 'data.bin' })
      const overwrite = await client.callTool({ name: 'remote_push', arguments: { local_path: 'data.bin', remote_path: 'data.bin' } })
      assert.equal(overwrite.isError, true)
      await call('remote_pull', { remote_path: 'data.bin', local_path: 'downloaded/data.bin' })
      assert.deepEqual(await readFile(join(project, 'downloaded/data.bin')), bytes)
    })

    await t.test('failed SFTP reads, writes and renames preserve existing destination contents', async () => {
      await writeFile(join(project, 'keep.bin'), 'original local')
      faults.readPath = 'data.bin'
      const pull = await client.callTool({ name: 'remote_pull', arguments: { remote_path: 'data.bin', local_path: 'keep.bin', overwrite: true } })
      assert.equal(pull.isError, true)
      assert.equal(await readFile(join(project, 'keep.bin'), 'utf8'), 'original local')
      faults.readPath = undefined
      faults.writePath = 'data.bin'
      await writeFile(join(project, 'data.bin'), 'changed local')
      const push = await client.callTool({ name: 'remote_push', arguments: { local_path: 'data.bin', remote_path: 'data.bin', overwrite: true } })
      assert.equal(push.isError, true)
      assert.deepEqual(await readFile(join(remote, 'data.bin')), Buffer.from([0, 1, 255, 127]))
      faults.writePath = undefined
      faults.renamePath = 'moved/a.txt'
      const patch = await client.callTool({ name: 'remote_apply_patch', arguments: { patch: '*** Begin Patch\n*** Update File: moved/a.txt\n@@\n-alpha\n+changed\n*** End Patch' } })
      assert.equal(patch.isError, true)
      assert.equal(await readFile(join(remote, 'moved/a.txt'), 'utf8'), 'alpha\nBETA\n')
      faults.renamePath = undefined
    })

    await t.test('config is reloaded and changed host keys are rejected', async () => {
      runtime.pool.dispose()
      const path = join(project, '.dsh', 'known_hosts.json')
      const known = JSON.parse(await readFile(path, 'utf8'))
      known.hosts[`127.0.0.1:${ssh.port}`].fingerprint = 'changed-key'
      await writeFile(path, JSON.stringify(known))
      const rejected = await client.callTool({ name: 'remote_exec_command', arguments: { cmd: 'echo should-not-run' } })
      assert.equal(rejected.isError, true)
      assert.match(textOf(rejected), /REMOTE_HOST_KEY_MISMATCH/)
      await writeFile(config, 'remote:\n  host: changed\n')
      const badConfig = await client.callTool({ name: 'remote_exec_command', arguments: { cmd: 'true' } })
      assert.equal(badConfig.isError, true)
      assert.match(textOf(badConfig), /REMOTE_CONFIG_INVALID/)
    })
  } finally {
    await client.close()
    await runtime.dispose()
    await ssh.close()
    await rm(root, { recursive: true, force: true })
  }
})

test('stdio manifest exposes Codex-shaped tools and binds explicit project independently of cwd', async () => {
  const pluginRoot = resolve(import.meta.dirname, '../..')
  const config = JSON.parse(await readFile(join(pluginRoot, 'mcp.json'), 'utf8'))
  const entry = config.mcpServers.remote as { command: string; args: string[] }
  const project = await mkdtemp(join(tmpdir(), 'codex-remote-stdio-'))
  const client = new Client({ name: 'stdio-test', version: '1' })
  const transport = new StdioClientTransport({
    command: entry.command,
    args: [...entry.args.map((arg) => arg.replaceAll('${PLUGIN_ROOT}', pluginRoot)), '--project-dir', project],
    cwd: tmpdir(),
  })
  try {
    await client.connect(transport)
    const tools = (await client.listTools()).tools
    assert.deepEqual(tools.map((t) => t.name).sort(), ['remote_apply_patch', 'remote_exec_command', 'remote_pull', 'remote_push', 'remote_write_stdin'])
    const exec = tools.find((t) => t.name === 'remote_exec_command')!
    assert.deepEqual(Object.keys(exec.inputSchema.properties!).sort(), ['cmd', 'login', 'max_output_tokens', 'shell', 'tty', 'workdir', 'yield_time_ms'])
    const result = await client.callTool({ name: 'remote_exec_command', arguments: { cmd: 'pwd' } })
    assert.equal(result.isError, true)
    assert.ok(textOf(result).includes(join(project, '.dsh/config.yml')))
    assert.match(client.getInstructions()!, /remote_write_stdin/)
  } finally {
    await client.close()
    await rm(project, { recursive: true, force: true })
  }
})
