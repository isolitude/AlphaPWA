import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { closeSync, existsSync, fstatSync, mkdirSync, openSync, readFileSync, readSync, renameSync, statSync, unlinkSync, writeSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, posix, resolve } from 'node:path'
import test from 'node:test'
import { Client as McpClient } from '@modelcontextprotocol/sdk/client/index.js'
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js'
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js'
import ssh2 from 'ssh2'
import type { SFTPWrapper } from 'ssh2'
import { createAgyRemoteRuntime } from '../src/server.ts'

const { Server: SshServer, utils: sshUtils } = ssh2

const STATUS_OK = 0
const STATUS_EOF = 1
const STATUS_NO_SUCH_FILE = 2
const STATUS_FAILURE = 4

const OPEN_READ = 0x01
const OPEN_WRITE = 0x02
const OPEN_APPEND = 0x04
const OPEN_CREAT = 0x08
const OPEN_TRUNC = 0x10
const OPEN_EXCL = 0x20

function toNodeFlags(pflags: number): number {
  let flags = 0
  if ((pflags & OPEN_READ) && (pflags & OPEN_WRITE)) flags = 2 // O_RDWR
  else if (pflags & OPEN_WRITE) flags = 1 // O_WRONLY
  else flags = 0 // O_RDONLY

  const constants = ssh2Flags()
  let out = flags === 2 ? constants.O_RDWR : flags === 1 ? constants.O_WRONLY : constants.O_RDONLY
  if (pflags & OPEN_CREAT) out |= constants.O_CREAT
  if (pflags & OPEN_TRUNC) out |= constants.O_TRUNC
  if (pflags & OPEN_EXCL) out |= constants.O_EXCL
  if (pflags & OPEN_APPEND) out |= constants.O_APPEND
  return out
}

function ssh2Flags() {
  return {
    O_RDONLY: 0,
    O_WRONLY: 1,
    O_RDWR: 2,
    O_CREAT: 0o100,
    O_EXCL: 0o200,
    O_TRUNC: 0o1000,
    O_APPEND: 0o2000,
  }
}

function resolveUnderRemote(remoteRoot: string, rawPath: string): string {
  const norm = posix.normalize(rawPath.startsWith('/') ? rawPath : `${remoteRoot}/${rawPath}`)
  if (norm !== remoteRoot && !norm.startsWith(`${remoteRoot}/`)) {
    throw new Error(`outside remoteRoot: ${rawPath}`)
  }
  return resolve(remoteRoot, norm.slice(remoteRoot.length).replace(/^\/+/, ''))
}

function attachSftpHandlers(sftp: SFTPWrapper, remoteRoot: string): void {
  const handles = new Map<number, { fd: number; path: string; append: boolean }>()
  let nextHandle = 1

  const allocHandle = (fd: number, path: string, append: boolean): Buffer => {
    const id = nextHandle++
    handles.set(id, { fd, path, append })
    const buf = Buffer.alloc(4)
    buf.writeUInt32BE(id, 0)
    return buf
  }

  const getHandle = (buf: Buffer): { id: number; fd: number; path: string; append: boolean } | undefined => {
    if (buf.length < 4) return undefined
    const id = buf.readUInt32BE(0)
    const entry = handles.get(id)
    return entry ? { id, ...entry } : undefined
  }

  const sendStat = (reqid: number, targetPath: string): void => {
    try {
      const localPath = resolveUnderRemote(remoteRoot, targetPath)
      const st = statSync(localPath)
      sftp.attrs(reqid, {
        mode: st.mode,
        uid: st.uid,
        gid: st.gid,
        size: st.size,
        atime: Math.floor(st.atimeMs / 1000),
        mtime: Math.floor(st.mtimeMs / 1000),
      })
    } catch {
      sftp.status(reqid, STATUS_NO_SUCH_FILE)
    }
  }

  sftp.on('STAT', sendStat)
  sftp.on('LSTAT', sendStat)
  sftp.on('REALPATH', (reqid, path) => {
    const norm = posix.normalize(path === '.' || path === '' ? remoteRoot : path)
    sftp.name(reqid, [{ filename: norm, longname: norm, attrs: { mode: 0o755, uid: 0, gid: 0, size: 0, atime: 0, mtime: 0 } }])
  })
  sftp.on('MKDIR', (reqid, path) => {
    try {
      const localPath = resolveUnderRemote(remoteRoot, path)
      mkdirSync(localPath, { recursive: true })
      sftp.status(reqid, STATUS_OK)
    } catch {
      sftp.status(reqid, STATUS_FAILURE)
    }
  })
  sftp.on('OPEN', (reqid, filename, flags) => {
    try {
      const localPath = resolveUnderRemote(remoteRoot, filename)
      const fd = openSync(localPath, toNodeFlags(flags), 0o644)
      sftp.handle(reqid, allocHandle(fd, localPath, (flags & OPEN_APPEND) !== 0))
    } catch {
      sftp.status(reqid, STATUS_NO_SUCH_FILE)
    }
  })
  sftp.on('READ', (reqid, handleBuf, offset, length) => {
    const h = getHandle(handleBuf)
    if (!h) {
      sftp.status(reqid, STATUS_FAILURE)
      return
    }
    const buf = Buffer.alloc(length)
    const n = readSync(h.fd, buf, 0, length, offset)
    if (n === 0) sftp.status(reqid, STATUS_EOF)
    else sftp.data(reqid, buf.subarray(0, n))
  })
  sftp.on('WRITE', (reqid, handleBuf, offset, data) => {
    const h = getHandle(handleBuf)
    if (!h) {
      sftp.status(reqid, STATUS_FAILURE)
      return
    }
    try {
      const writePos = h.append ? fstatSync(h.fd).size : offset
      writeSync(h.fd, data, 0, data.length, writePos)
      sftp.status(reqid, STATUS_OK)
    } catch {
      sftp.status(reqid, STATUS_FAILURE)
    }
  })
  sftp.on('CLOSE', (reqid, handleBuf) => {
    const h = getHandle(handleBuf)
    if (h) {
      handles.delete(h.id)
      try {
        closeSync(h.fd)
      } catch {
        /* ignore */
      }
    }
    sftp.status(reqid, STATUS_OK)
  })
  sftp.on('RENAME', (reqid, oldPath, newPath) => {
    try {
      renameSync(resolveUnderRemote(remoteRoot, oldPath), resolveUnderRemote(remoteRoot, newPath))
      sftp.status(reqid, STATUS_OK)
    } catch {
      sftp.status(reqid, STATUS_FAILURE)
    }
  })
  sftp.on('REMOVE', (reqid, path) => {
    try {
      unlinkSync(resolveUnderRemote(remoteRoot, path))
      sftp.status(reqid, STATUS_OK)
    } catch {
      sftp.status(reqid, STATUS_NO_SUCH_FILE)
    }
  })
}

async function startMockSshServer(hostPrivateKey: string, allowedUserPubKey: string, remoteRoot: string): Promise<{
  port: number
  close: () => Promise<void>
}> {
  const parsedPub = sshUtils.parseKey(allowedUserPubKey)
  if (parsedPub instanceof Error) throw parsedPub
  const expectedPubRaw = parsedPub.getPublicSSH()

  const server = new SshServer({ hostKeys: [hostPrivateKey] }, (client) => {
    client.on('error', () => {
      /* client disconnects during handshake on host key mismatch */
    })
    client.on('authentication', (ctx) => {
      if (ctx.method === 'publickey' && ctx.key.data.equals(expectedPubRaw)) {
        if (ctx.signature && ctx.blob) {
          const ok = parsedPub.verify(ctx.blob, ctx.signature, ctx.hashAlgo)
          if (ok) ctx.accept()
          else ctx.reject()
        } else {
          ctx.accept()
        }
        return
      }
      ctx.reject(['publickey'])
    })

    client.on('ready', () => {
      client.on('session', (accept) => {
        const session = accept()
        session.on('sftp', (acceptSftp) => {
          const sftp = acceptSftp()
          attachSftpHandlers(sftp, remoteRoot)
        })
        session.on('exec', (acceptExec, _rejectExec, info) => {
          const channel = acceptExec()
          const child = spawn('bash', ['-c', info.command], {
            stdio: ['pipe', 'pipe', 'pipe'],
            detached: true,
          })
          channel.on('data', (chunk: Buffer) => {
            if (!child.stdin.destroyed) child.stdin.write(chunk)
          })
          channel.on('eof', () => {
            if (!child.stdin.destroyed) child.stdin.end()
          })
          child.stdout.on('data', (d: Buffer) => {
            if (!channel.destroyed) channel.stdout.write(d)
          })
          child.stderr.on('data', (d: Buffer) => {
            if (!channel.destroyed) channel.stderr.write(d)
          })
          session.on('signal', (acceptSig, _rejectSig, sigInfo) => {
            acceptSig?.()
            const sigName = `SIG${sigInfo.name}` as NodeJS.Signals
            if (child.pid !== undefined) {
              try {
                process.kill(-child.pid, sigName)
              } catch {
                try {
                  child.kill(sigName)
                } catch {
                  /* ignore */
                }
              }
            }
          })
          child.on('close', (code, signal) => {
            if (!channel.destroyed) {
              if (signal !== null) channel.exit(signal.replace(/^SIG/, ''), false, '')
              else channel.exit(code ?? 0)
              channel.close()
            }
          })
        })
      })
    })
  })

  await new Promise<void>((resolveListen) => {
    server.listen(0, '127.0.0.1', () => resolveListen())
  })
  const addr = server.address()
  if (typeof addr !== 'object' || addr === null) throw new Error('failed to bind mock SSH server')

  return {
    port: addr.port,
    close: () =>
      new Promise<void>((resolveClose) => {
        server.close(() => resolveClose())
      }),
  }
}

function textOf(res: Awaited<ReturnType<McpClient['callTool']>>): string {
  return (res.content as Array<{ type: string; text?: string }>)
    .filter((c) => c.type === 'text')
    .map((c) => c.text ?? '')
    .join('\n')
}

test('agy-remote MCP E2E: TOFU, mismatch abort, files, SFTP transfer, background wait-bridge & manage_task', async () => {
  const workDir = await mkdtemp(join(tmpdir(), 'agy-remote-e2e-'))
  const projectRoot = join(workDir, 'project')
  const remoteRoot = join(workDir, 'remote_root')
  await mkdir(join(projectRoot, '.dsh', 'secrets'), { recursive: true })
  await mkdir(remoteRoot, { recursive: true })

  const hostKeys1 = sshUtils.generateKeyPairSync('ed25519')
  const hostKeys2 = sshUtils.generateKeyPairSync('ed25519')
  const userKeys = sshUtils.generateKeyPairSync('ed25519')
  await writeFile(join(projectRoot, '.dsh', 'secrets', 'id_ed25519'), userKeys.private, { mode: 0o600 })

  const sshServer1 = await startMockSshServer(hostKeys1.private, userKeys.public, remoteRoot)
  await writeFile(
    join(projectRoot, '.dsh', 'config.yml'),
    [
      'remote:',
      '  host: 127.0.0.1',
      `  port: ${sshServer1.port}`,
      '  user: tester',
      `  remoteRoot: ${remoteRoot}`,
      '  auth:',
      '    kind: key',
      '    keyPath: ./.dsh/secrets/id_ed25519',
    ].join('\n'),
    'utf8',
  )

  const runtime = createAgyRemoteRuntime({
    initialProjectRoot: projectRoot,
    lockProjectRoot: true,
    poolOptions: { graceMs: 200, idleTimeoutMs: 5_000 },
  })
  await runtime.tasks.startWaitServer()

  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair()
  const mcpClient = new McpClient({ name: 'test-client', version: '1.0.0' })
  await Promise.all([runtime.server.connect(serverTransport), mcpClient.connect(clientTransport)])

  try {
    // 1. First remote_run_command auto-trusts host key and runs command.
    const cmdRes = await mcpClient.callTool({
      name: 'remote_run_command',
      arguments: { command: 'pwd && echo "hello agy"', wait_ms_before_async: 5000 },
    })
    assert.notEqual(cmdRes.isError, true)
    const cmdText = textOf(cmdRes)
    assert.match(cmdText, /trusted & pinned SHA256:/)
    assert.match(cmdText, /hello agy/)
    assert.ok(existsSync(join(projectRoot, '.dsh', 'known_hosts.json')))

    // 2. Write / overwrite / append / read / edit alignment with agy.
    const w1 = await mcpClient.callTool({
      name: 'remote_write_file',
      arguments: { path: 'nested/notes.txt', content: 'alpha\nbeta\nalpha\n' },
    })
    assert.notEqual(w1.isError, true)
    assert.match(textOf(w1), /Created file/)

    // Default overwrite=false refuses overwrite.
    const wFail = await mcpClient.callTool({
      name: 'remote_write_file',
      arguments: { path: 'nested/notes.txt', content: 'nope' },
    })
    assert.equal(wFail.isError, true)
    assert.match(textOf(wFail), /REMOTE_ALREADY_EXISTS/)

    // Append works.
    const wAppend = await mcpClient.callTool({
      name: 'remote_write_file',
      arguments: { path: 'nested/notes.txt', content: 'gamma\n', append: true },
    })
    assert.notEqual(wAppend.isError, true)

    // Edit replaces ALL occurrences of target (matching agy edit_file).
    const edRes = await mcpClient.callTool({
      name: 'remote_edit_file',
      arguments: { path: 'nested/notes.txt', target: 'alpha', replacement: 'ALPHA' },
    })
    assert.notEqual(edRes.isError, true)
    assert.match(textOf(edRes), /2 occurrences replaced/)

    // Read with start_line / end_line.
    const rdRes = await mcpClient.callTool({
      name: 'remote_read_file',
      arguments: { path: 'nested/notes.txt', start_line: 2, end_line: 4 },
    })
    assert.notEqual(rdRes.isError, true)
    assert.match(textOf(rdRes), /2: beta\n3: ALPHA\n4: gamma/)

    // 3. Push & Pull SFTP transfers.
    await writeFile(join(projectRoot, 'local_script.py'), 'print("ok")\n', 'utf8')
    const pushRes = await mcpClient.callTool({
      name: 'remote_push',
      arguments: { local_path: 'local_script.py', remote_path: 'scripts/job.py' },
    })
    assert.notEqual(pushRes.isError, true)
    assert.equal(await readFile(join(remoteRoot, 'scripts/job.py'), 'utf8'), 'print("ok")\n')

    const pullRes = await mcpClient.callTool({
      name: 'remote_pull',
      arguments: { remote_path: 'nested/notes.txt', local_path: 'pulled/notes.txt' },
    })
    assert.notEqual(pullRes.isError, true)
    assert.equal(await readFile(join(projectRoot, 'pulled/notes.txt'), 'utf8'), 'ALPHA\nbeta\nALPHA\ngamma\n')

    // 4. Long task -> background + wait-task.ts reactive wakeup bridge.
    const bgRes = await mcpClient.callTool({
      name: 'remote_run_command',
      arguments: {
        command: 'sleep 0.9 && echo "gpu-job-done"',
        wait_ms_before_async: 500,
      },
    })
    assert.notEqual(bgRes.isError, true)
    const bgText = textOf(bgRes)
    const taskIdMatch = /task_id:\s*(\S+)/.exec(bgText)
    const waitMatch = /wait_command:\s*(.+)/.exec(bgText)
    assert.ok(taskIdMatch?.[1], `expected task_id in:\n${bgText}`)
    assert.ok(waitMatch?.[1], `expected wait_command in:\n${bgText}`)

    // Run the emitted wait_command in a real child process and verify it exits 0 with output tail.
    const waitResult = await new Promise<{ code: number | null; stdout: string; stderr: string }>((resolveWait) => {
      const p = spawn('sh', ['-c', waitMatch[1]!], { stdio: ['ignore', 'pipe', 'pipe'] })
      let stdout = ''
      let stderr = ''
      p.stdout.on('data', (d: Buffer) => { stdout += d.toString('utf8') })
      p.stderr.on('data', (d: Buffer) => { stderr += d.toString('utf8') })
      p.on('close', (code) => resolveWait({ code, stdout, stderr }))
    })
    assert.equal(waitResult.code, 0, waitResult.stderr)
    assert.match(waitResult.stdout, /status: completed, exit_code: 0/)
    assert.match(waitResult.stdout, /gpu-job-done/)

    // 5. remote_manage_task: send_input, status, list, kill.
    const interactiveRes = await mcpClient.callTool({
      name: 'remote_run_command',
      arguments: {
        command: 'IFS= read -r line; echo "got:$line"; sleep 30',
        is_daemon: true,
      },
    })
    assert.notEqual(interactiveRes.isError, true)
    const interactiveTaskId = /task_id:\s*(\S+)/.exec(textOf(interactiveRes))?.[1]
    assert.ok(interactiveTaskId)

    const sendRes = await mcpClient.callTool({
      name: 'remote_manage_task',
      arguments: { action: 'send_input', task_id: interactiveTaskId, input: 'ping42\n' },
    })
    assert.notEqual(sendRes.isError, true)

    await new Promise((r) => setTimeout(r, 250))
    const statusRes = await mcpClient.callTool({
      name: 'remote_manage_task',
      arguments: { action: 'status', task_id: interactiveTaskId },
    })
    assert.match(textOf(statusRes), /got:ping42/)

    const listRes = await mcpClient.callTool({
      name: 'remote_manage_task',
      arguments: { action: 'list' },
    })
    assert.match(textOf(listRes), new RegExp(interactiveTaskId))

    const killRes = await mcpClient.callTool({
      name: 'remote_manage_task',
      arguments: { action: 'kill', task_id: interactiveTaskId },
    })
    assert.match(textOf(killRes), /killed/)

    // 6. Simulate host key change on same port/host -> immediate mismatch abort!
    await sshServer1.close()
    runtime.pool.dispose()
    const sshServer2 = await startMockSshServer(hostKeys2.private, userKeys.public, remoteRoot)
    try {
      // Reuse same host:port in known_hosts.json by copying entry to new port to simulate key rotation on same host:port.
      const khPath = join(projectRoot, '.dsh', 'known_hosts.json')
      const kh = JSON.parse(readFileSync(khPath, 'utf8')) as { version: number; hosts: Record<string, { fingerprint: string; firstSeenAt: string }> }
      kh.hosts[`127.0.0.1:${sshServer2.port}`] = kh.hosts[`127.0.0.1:${sshServer1.port}`]!
      await writeFile(khPath, JSON.stringify(kh, null, 2), 'utf8')
      await writeFile(
        join(projectRoot, '.dsh', 'config.yml'),
        [
          'remote:',
          '  host: 127.0.0.1',
          `  port: ${sshServer2.port}`,
          '  user: tester',
          `  remoteRoot: ${remoteRoot}`,
          '  auth:',
          '    kind: key',
          '    keyPath: ./.dsh/secrets/id_ed25519',
        ].join('\n'),
        'utf8',
      )

      const mismatchRes = await mcpClient.callTool({
        name: 'remote_run_command',
        arguments: { command: 'echo should-not-run' },
      })
      assert.equal(mismatchRes.isError, true)
      assert.match(textOf(mismatchRes), /REMOTE_HOST_KEY_MISMATCH/)
      assert.match(textOf(mismatchRes), /HOST KEY CHANGED/)
    } finally {
      await sshServer2.close()
    }
  } finally {
    await mcpClient.close()
    await runtime.dispose()
    await rm(workDir, { recursive: true, force: true })
  }
})

test('stdio launch via mcp_config.json exposes all 7 tools and binds strictly to cwd', async () => {
  const pluginRoot = resolve(import.meta.dirname, '..', '..')
  const mcpConfig = JSON.parse(readFileSync(join(pluginRoot, 'mcp_config.json'), 'utf8')) as {
    mcpServers: { 'agy-remote': { command: string; args: string[] } }
  }
  const serverCfg = mcpConfig.mcpServers['agy-remote']
  const emptyProject = await mkdtemp(join(tmpdir(), 'agy-remote-stdio-proj-'))

  const transport = new StdioClientTransport({
    command: serverCfg.command,
    args: serverCfg.args,
    cwd: emptyProject,
    env: {
      ...process.env,
      PLUGIN_ROOT: pluginRoot,
    } as Record<string, string>,
  })
  const client = new McpClient({ name: 'stdio-smoke', version: '1.0.0' })
  try {
    await client.connect(transport)
    const listed = await client.listTools()
    const names = listed.tools.map((t) => t.name).sort()
    assert.deepEqual(names, [
      'remote_edit_file',
      'remote_manage_task',
      'remote_pull',
      'remote_push',
      'remote_read_file',
      'remote_run_command',
      'remote_write_file',
    ])

    const res = await client.callTool({
      name: 'remote_run_command',
      arguments: { command: 'echo hi' },
    })
    assert.equal(res.isError, true)
    assert.match(textOf(res), /REMOTE_CONFIG_MISSING/)
  } finally {
    await client.close()
    await rm(emptyProject, { recursive: true, force: true })
  }
})
