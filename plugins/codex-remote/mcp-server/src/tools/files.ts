import type { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { z } from 'zod'
import { errorResult, loadConnectionForCall, withNotes } from './context.ts'
import type { ToolContext } from './context.ts'

export function registerFileTools(server: McpServer, ctx: ToolContext): void {
  server.registerTool('remote_apply_patch', {
    description: 'Apply the same *** Begin Patch / *** End Patch format as apply_patch to remote UTF-8 files over SFTP. Supports Add File, Delete File, Update File, Move to, @@ context and End of File. MCP takes the freeform patch in the patch string field. Relative paths resolve against remoteRoot; paths must stay inside remoteRoot. All hunks are validated before writing; each file is published separately.',
    inputSchema: { patch: z.string().min(1).describe('The complete Codex apply_patch text, including Begin Patch and End Patch markers.') },
  }, async (args) => {
    try {
      const connection = await loadConnectionForCall(ctx)
      const { result, notes } = await ctx.pool.applyPatch(connection, args.patch)
      return { content: [{ type: 'text' as const, text: withNotes(result, notes) }] }
    } catch (err) { return errorResult(err) }
  })
}
