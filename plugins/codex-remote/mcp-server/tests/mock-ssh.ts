import { spawn } from 'node:child_process'
import { closeSync, fstatSync, mkdirSync, openSync, readSync, renameSync, statSync, unlinkSync, writeSync } from 'node:fs'
import { posix, resolve } from 'node:path'
import ssh2 from 'ssh2'
import type { SFTPWrapper } from 'ssh2'

const { Server: SshServer, utils: sshUtils } = ssh2

export interface MockFaults { readPath?: string; writePath?: string; renamePath?: string }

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

function attachSftpHandlers(sftp: SFTPWrapper, remoteRoot: string, faults: MockFaults): void {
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
  sftp.on('OPEN', (reqid, filename, flags, attrs) => {
    try {
      const localPath = resolveUnderRemote(remoteRoot, filename)
      const fd = openSync(localPath, toNodeFlags(flags), attrs.mode ?? 0o644)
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
    if (faults.readPath && h.path === posix.join(remoteRoot, faults.readPath)) {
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
    if (faults.writePath && h.path.startsWith(`${posix.join(remoteRoot, faults.writePath)}.codex-tmp-`)) {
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
    if (faults.renamePath && newPath === posix.join(remoteRoot, faults.renamePath)) {
      sftp.status(reqid, STATUS_FAILURE)
      return
    }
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

export async function startMockSshServer(hostPrivateKey: string, allowedUserPubKey: string, remoteRoot: string, faults: MockFaults = {}): Promise<{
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
        session.on('pty', (accept) => { accept() })
        session.on('sftp', (acceptSftp) => {
          const sftp = acceptSftp()
          attachSftpHandlers(sftp, remoteRoot, faults)
        })
        session.on('exec', (acceptExec, _rejectExec, info) => {
          const channel = acceptExec()
          const child = spawn('bash', ['-c', info.command], {
            stdio: ['pipe', 'pipe', 'pipe'],
            detached: true,
          })
          channel.on('data', (chunk: Buffer) => {
            // Simulate the terminal's ISIG handling for the mock PTY.
            if (chunk.includes(3)) {
              try { process.kill(-child.pid!, 'SIGINT') } catch { /* exited */ }
            } else if (!child.stdin.destroyed) child.stdin.write(chunk)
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
