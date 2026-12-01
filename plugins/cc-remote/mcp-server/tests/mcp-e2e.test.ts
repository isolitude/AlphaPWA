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
import { createCcRemoteRuntime } from '../src/server.ts'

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
          // ssh2's server emits the client's EOF on the Session object, not on the exec channel.
          session.on('eof', () => {
            if (!child.stdin.destroyed) child.stdin.end()
          })
          child.stdout.on('data', (d: Buffer) => {
            if (!channel.destroyed) channel.stdout.write(d)
          })
          child.stderr.on('data', (d: Buffer) => {
            if (!channel.destroyed) channel.stderr.write(d)
          })
          // Like OpenSSH 8.0 on the real server, accept SSH "signal" requests but do nothing with them,
          // so the tests fail if stopping a task depends on them.
          session.on('signal', (acceptSig) => {
            acceptSig?.()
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

test('cc-remote MCP E2E: TOFU, mismatch abort, files, SFTP transfer, background wait-bridge & task tools', async () => {
  const workDir = await mkdtemp(join(tmpdir(), 'cc-remote-e2e-'))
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

  const runtime = createCcRemoteRuntime({
    initialProjectRoot: projectRoot,
    lockProjectRoot: true,
    poolOptions: { graceMs: 200, idleTimeoutMs: 5_000 },
  })
  await runtime.tasks.startWaitServer()

  const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair()
  const mcpClient = new McpClient({ name: 'test-client', version: '1.0.0' })
  await Promise.all([runtime.server.connect(serverTransport), mcpClient.connect(clientTransport)])

  try {
    // 1. First remote_bash auto-trusts the host key and runs the command.
    const cmdRes = await mcpClient.callTool({
      name: 'remote_bash',
      arguments: { command: 'pwd && echo "hello cc"', description: 'smoke' },
    })
    assert.notEqual(cmdRes.isError, true)
    const cmdText = textOf(cmdRes)
    assert.match(cmdText, /trusted & pinned SHA256:/)
    assert.match(cmdText, /hello cc/)
    assert.match(cmdText, /\[exit code: 0\]/)
    assert.ok(existsSync(join(projectRoot, '.dsh', 'known_hosts.json')))

    // Stdin is closed, like the built-in Bash tool: readers see EOF instead of hanging.
    const eofRes = await mcpClient.callTool({
      name: 'remote_bash',
      arguments: { command: 'cat; echo eof-reached', timeout: 5000 },
    })
    assert.match(textOf(eofRes), /eof-reached/)

    // 2. Write / Edit / Read contract, aligned with Claude Code's Write, Edit and Read.
    const w1 = await mcpClient.callTool({
      name: 'remote_write',
      arguments: { file_path: 'nested/notes.txt', content: 'alpha\nbeta\nalpha\n' },
    })
    assert.notEqual(w1.isError, true)
    assert.match(textOf(w1), /Created file/)

    // The file was written by this session, so it counts as read: overwrite is allowed.
    const w1b = await mcpClient.callTool({
      name: 'remote_write',
      arguments: { file_path: 'nested/notes.txt', content: 'alpha\nbeta\nalpha\n' },
    })
    assert.notEqual(w1b.isError, true)
    assert.match(textOf(w1b), /Overwrote file/)

    // A file this session never read is protected from remote_write and remote_edit.
    await writeFile(join(remoteRoot, 'preexisting.txt'), 'keep me\n', 'utf8')
    const unreadWrite = await mcpClient.callTool({
      name: 'remote_write',
      arguments: { file_path: 'preexisting.txt', content: 'clobber' },
    })
    assert.equal(unreadWrite.isError, true)
    assert.match(textOf(unreadWrite), /READ_REQUIRED/)
    const unreadEdit = await mcpClient.callTool({
      name: 'remote_edit',
      arguments: { file_path: 'preexisting.txt', old_string: 'keep', new_string: 'lose' },
    })
    assert.equal(unreadEdit.isError, true)
    assert.match(textOf(unreadEdit), /READ_REQUIRED/)
    assert.equal(await readFile(join(remoteRoot, 'preexisting.txt'), 'utf8'), 'keep me\n')

    // After remote_read the same write succeeds.
    const preRead = await mcpClient.callTool({ name: 'remote_read', arguments: { file_path: 'preexisting.txt' } })
    assert.match(textOf(preRead), /keep me/)
    const readWrite = await mcpClient.callTool({
      name: 'remote_write',
      arguments: { file_path: 'preexisting.txt', content: 'replaced\n' },
    })
    assert.notEqual(readWrite.isError, true)

    // A change made behind our back invalidates the read for remote_write.
    await new Promise((r) => setTimeout(r, 1100))
    await writeFile(join(remoteRoot, 'preexisting.txt'), 'external edit that is longer\n', 'utf8')
    const staleWrite = await mcpClient.callTool({
      name: 'remote_write',
      arguments: { file_path: 'preexisting.txt', content: 'again' },
    })
    assert.equal(staleWrite.isError, true)
    assert.match(textOf(staleWrite), /FILE_MODIFIED/)

    // old_string must be unique unless replace_all is set.
    const ambiguous = await mcpClient.callTool({
      name: 'remote_edit',
      arguments: { file_path: 'nested/notes.txt', old_string: 'alpha', new_string: 'ALPHA' },
    })
    assert.equal(ambiguous.isError, true)
    assert.match(textOf(ambiguous), /EDIT_NOT_UNIQUE/)
    assert.match(textOf(ambiguous), /2 times/)
    assert.equal(await readFile(join(remoteRoot, 'nested/notes.txt'), 'utf8'), 'alpha\nbeta\nalpha\n')

    const missing = await mcpClient.callTool({
      name: 'remote_edit',
      arguments: { file_path: 'nested/notes.txt', old_string: 'zeta', new_string: 'x' },
    })
    assert.equal(missing.isError, true)
    assert.match(textOf(missing), /not found/)

    const one = await mcpClient.callTool({
      name: 'remote_edit',
      arguments: { file_path: 'nested/notes.txt', old_string: 'beta\nalpha', new_string: 'beta\nGAMMA' },
    })
    assert.notEqual(one.isError, true)
    assert.match(textOf(one), /1 occurrence replaced/)

    const all = await mcpClient.callTool({
      name: 'remote_edit',
      arguments: { file_path: 'nested/notes.txt', old_string: 'alpha', new_string: 'ALPHA', replace_all: true },
    })
    assert.notEqual(all.isError, true)
    assert.match(textOf(all), /1 occurrence replaced/)
    assert.equal(await readFile(join(remoteRoot, 'nested/notes.txt'), 'utf8'), 'ALPHA\nbeta\nGAMMA\n')

    // Read: offset/limit, numbered lines, notices for empty and out-of-range reads.
    const rdRes = await mcpClient.callTool({
      name: 'remote_read',
      arguments: { file_path: 'nested/notes.txt', offset: 2, limit: 2 },
    })
    assert.notEqual(rdRes.isError, true)
    assert.match(textOf(rdRes), /^\s+2\u2192beta\n\s+3\u2192GAMMA$/)
    const pastEnd = await mcpClient.callTool({
      name: 'remote_read',
      arguments: { file_path: 'nested/notes.txt', offset: 50 },
    })
    assert.match(textOf(pastEnd), /offset 50 is past the end/)
    await writeFile(join(remoteRoot, 'empty.txt'), '', 'utf8')
    const emptyRead = await mcpClient.callTool({ name: 'remote_read', arguments: { file_path: 'empty.txt' } })
    assert.match(textOf(emptyRead), /contents are empty/)

    // A capped read says so and does not satisfy read-before-write.
    await writeFile(join(remoteRoot, 'long.txt'), Array.from({ length: 2500 }, (_, i) => `row ${i + 1}`).join('\n') + '\n', 'utf8')
    const longRead = await mcpClient.callTool({ name: 'remote_read', arguments: { file_path: 'long.txt' } })
    assert.match(textOf(longRead), /PARTIAL view: lines 1-2000 of 2500\. Call again with offset: 2001/)
    const partialEdit = await mcpClient.callTool({
      name: 'remote_edit',
      arguments: { file_path: 'long.txt', old_string: 'row 7\n', new_string: 'seven\n' },
    })
    assert.equal(partialEdit.isError, true)
    assert.match(textOf(partialEdit), /READ_REQUIRED/)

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
    assert.equal(await readFile(join(projectRoot, 'pulled/notes.txt'), 'utf8'), 'ALPHA\nbeta\nGAMMA\n')

    // 4. run_in_background -> task_id + wait_command; the bridge wakes a real child process.
    const bgRes = await mcpClient.callTool({
      name: 'remote_bash',
      arguments: { command: 'sleep 0.9 && echo "gpu-job-done"', run_in_background: true },
    })
    assert.notEqual(bgRes.isError, true)
    const bgText = textOf(bgRes)
    assert.match(bgText, /running in the background/)
    assert.match(bgText, /run_in_background: true/)
    const taskIdMatch = /task_id:\s*(\S+)/.exec(bgText)
    const waitMatch = /wait_command:\s*(.+)/.exec(bgText)
    assert.ok(taskIdMatch?.[1], `expected task_id in:\n${bgText}`)
    assert.ok(waitMatch?.[1], `expected wait_command in:\n${bgText}`)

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

    // A foreground command that outlives `timeout` moves to the background and keeps running.
    const movedRes = await mcpClient.callTool({
      name: 'remote_bash',
      arguments: { command: 'echo first; sleep 30; echo never', timeout: 700 },
    })
    const movedText = textOf(movedRes)
    assert.match(movedText, /did not complete within its 1s timeout and was moved to the background/)
    assert.match(movedText, /first/)
    const movedId = /task_id:\s*(\S+)/.exec(movedText)?.[1]
    assert.ok(movedId)

    // 5. remote_task_output (list + incremental output) and remote_task_stop.
    const listRes = await mcpClient.callTool({ name: 'remote_task_output', arguments: {} })
    assert.match(textOf(listRes), new RegExp(`${movedId} \\[running\\]`))
    const outRes = await mcpClient.callTool({ name: 'remote_task_output', arguments: { task_id: movedId } })
    assert.match(textOf(outRes), /status: running/)
    const stopRes = await mcpClient.callTool({ name: 'remote_task_stop', arguments: { task_id: movedId } })
    assert.match(textOf(stopRes), /killed/)
    await new Promise((r) => setTimeout(r, 500))
    const afterStop = await mcpClient.callTool({ name: 'remote_task_output', arguments: { task_id: movedId } })
    assert.match(textOf(afterStop), /status: killed/)
    // The internal process-group marker must never reach the model.
    assert.doesNotMatch(textOf(movedRes) + textOf(outRes) + textOf(afterStop), /__CC_REMOTE_PGID__/)

    // Stopping really ends the remote process tree, including a command that ignores SIGTERM.
    const isAlive = (pid: number): boolean => {
      try {
        process.kill(pid, 0)
        return true
      } catch {
        return false
      }
    }
    for (const [label, command] of [
      ['plain', `echo $$ > ${remoteRoot}/plain.pid; sleep 60`],
      ['ignores TERM', `trap '' TERM; echo $$ > ${remoteRoot}/term.pid; sleep 60`],
    ] as const) {
      const pidFile = join(remoteRoot, label === 'plain' ? 'plain.pid' : 'term.pid')
      const started = await mcpClient.callTool({
        name: 'remote_bash',
        arguments: { command, run_in_background: true },
      })
      const id = /task_id:\s*(\S+)/.exec(textOf(started))?.[1]
      assert.ok(id, label)
      let pid = 0
      for (let i = 0; i < 40 && pid === 0; i += 1) {
        await new Promise((r) => setTimeout(r, 100))
        try {
          pid = Number((await readFile(pidFile, 'utf8')).trim())
        } catch {
          /* not written yet */
        }
      }
      assert.ok(pid > 0 && isAlive(pid), `${label}: remote process should be running`)
      await mcpClient.callTool({ name: 'remote_task_stop', arguments: { task_id: id } })
      let gone = false
      for (let i = 0; i < 40 && !gone; i += 1) {
        await new Promise((r) => setTimeout(r, 100))
        gone = !isAlive(pid)
      }
      assert.ok(gone, `${label}: remote process ${pid} still alive after remote_task_stop`)
    }
    const unknownTask = await mcpClient.callTool({ name: 'remote_task_stop', arguments: { task_id: 'rt_nope' } })
    assert.equal(unknownTask.isError, true)
    assert.match(textOf(unknownTask), /TASK_NOT_FOUND/)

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
        name: 'remote_bash',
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

test('stdio launch via .mcp.json exposes the 8 tools, marks them alwaysLoad, and binds to the project dir', async () => {
  const pluginRoot = resolve(import.meta.dirname, '..', '..')
  const mcpConfig = JSON.parse(readFileSync(join(pluginRoot, '.mcp.json'), 'utf8')) as {
    mcpServers: Record<string, { command: string; args: string[]; alwaysLoad?: boolean }>
  }
  const serverCfg = mcpConfig.mcpServers['remote']!
  assert.equal(serverCfg.alwaysLoad, true)
  const emptyProject = await mkdtemp(join(tmpdir(), 'cc-remote-stdio-proj-'))

  // Claude Code substitutes the placeholders; do the same here.
  const args = serverCfg.args.map((a) =>
    a.replaceAll('${CLAUDE_PLUGIN_ROOT}', pluginRoot).replaceAll('${CLAUDE_PROJECT_DIR}', emptyProject),
  )
  const transport = new StdioClientTransport({
    command: serverCfg.command,
    args,
    cwd: tmpdir(),
    env: { ...process.env, CLAUDE_PLUGIN_ROOT: pluginRoot } as Record<string, string>,
  })
  const client = new McpClient({ name: 'stdio-smoke', version: '1.0.0' })
  try {
    await client.connect(transport)
    const listed = await client.listTools()
    const names = listed.tools.map((t) => t.name).sort()
    assert.deepEqual(names, [
      'remote_bash',
      'remote_edit',
      'remote_pull',
      'remote_push',
      'remote_read',
      'remote_task_output',
      'remote_task_stop',
      'remote_write',
    ])
    for (const tool of listed.tools) {
      assert.equal(tool._meta?.['anthropic/alwaysLoad'], true, `${tool.name} should load upfront`)
    }
    const instructions = client.getInstructions() ?? ''
    assert.ok(instructions.length > 0 && instructions.length <= 4096, `instructions length ${instructions.length}`)

    // cwd is tmpdir(), yet the server must read config from --project-dir.
    const res = await client.callTool({ name: 'remote_bash', arguments: { command: 'echo hi' } })
    assert.equal(res.isError, true)
    assert.match(textOf(res), /REMOTE_CONFIG_MISSING/)
    assert.ok(textOf(res).includes(emptyProject), textOf(res))
  } finally {
    await client.close()
    await rm(emptyProject, { recursive: true, force: true })
  }
})
