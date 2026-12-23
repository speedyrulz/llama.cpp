import { MessageRole, MessageType } from '#lib/enums/index.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { MigrationService } from '#lib/services/migration.service.ts';
import type { ExportedConversation } from '#lib/types/database.js';
import { filterByLeafNodeId } from '#lib/utils/branching.ts';
import { afterEach, describe, expect, it } from 'vitest';

function makeSession(id: string): ExportedConversation {
	return {
		conv: { currNode: `${id}-msg`, id, lastModified: 0, name: `Chat ${id}` },
		messages: [
			{
				children: [],
				content: `hello from ${id}`,
				convId: id,
				id: `${id}-msg`,
				parent: null,
				role: MessageRole.USER,
				timestamp: 0,
				type: MessageType.TEXT
			}
		]
	} as unknown as ExportedConversation;
}

afterEach(async () => {
	const conversations = await DatabaseService.getAllConversations();

	await DatabaseService.bulkDeleteConversations(conversations.map((conv) => conv.id));
});

/**
 * An import leaves a conversation already in the database untouched, so the
 * caller needs to know what was written to report it instead of echoing the
 * selection back at the user.
 */
describe('DatabaseService.importConversations', () => {
	it('reports the conversations it wrote', async () => {
		const { imported, skipped } = await DatabaseService.importConversations([
			makeSession('a'),
			makeSession('b')
		]);

		expect(imported.map((conv) => conv.id)).toEqual(['a', 'b']);
		expect(skipped).toEqual([]);
		expect(await DatabaseService.getConversationMessages('a')).toHaveLength(1);
	});

	it('reports an existing conversation as skipped and leaves it untouched', async () => {
		await DatabaseService.importConversations([makeSession('a')]);
		await DatabaseService.updateConversation('a', { name: 'Renamed locally' });

		const { imported, skipped } = await DatabaseService.importConversations([makeSession('a')]);

		expect(imported).toEqual([]);
		expect(skipped.map((conv) => conv.id)).toEqual(['a']);
		expect((await DatabaseService.getConversation('a'))?.name).toBe('Renamed locally');
	});

	it('imports the new conversations of a partially known selection', async () => {
		await DatabaseService.importConversations([makeSession('a')]);

		const { imported, skipped } = await DatabaseService.importConversations([
			makeSession('a'),
			makeSession('b')
		]);

		expect(imported.map((conv) => conv.id)).toEqual(['b']);
		expect(skipped.map((conv) => conv.id)).toEqual(['a']);
	});
});

describe('legacy message migration', () => {
	it('keeps the messages after a split tool call turn on the path', async () => {
		const row = (id: string, parent: string | null, role: MessageRole, child?: string) => ({
			children: child ? [child] : [],
			content: id,
			convId: 'm',
			id,
			parent,
			role,
			timestamp: Number(id) * 1000,
			toolCalls: '',
			type: MessageType.TEXT
		});
		const legacy = row('1', '0', MessageRole.ASSISTANT, '2');

		legacy.content =
			'look\n<<<AGENTIC_TOOL_CALL_START>>>\n<<<TOOL_NAME:ls>>>\n<<<TOOL_ARGS_START>>>{}<<<TOOL_ARGS_END>>>\nfile.txt\n<<<AGENTIC_TOOL_CALL_END>>>\nfound';
		await DatabaseService.importConversations([
			{
				conv: { currNode: '3', id: 'm', lastModified: 0, name: 'm' },
				messages: [
					row('0', null, MessageRole.USER, '1'),
					legacy,
					row('2', '1', MessageRole.USER, '3'),
					row('3', '2', MessageRole.ASSISTANT)
				]
			} as unknown as ExportedConversation
		]);

		MigrationService.resetState();
		await MigrationService.runAllMigrations();

		const messages = await DatabaseService.getConversationMessages('m');

		expect((await DatabaseService.getConversation('m'))?.currNode).toBe('3');
		expect(filterByLeafNodeId(messages, '3', true).map((m) => m.content)).toEqual([
			'0',
			'look',
			'file.txt',
			'found',
			'2',
			'3'
		]);

		// every link holds in both directions
		for (const message of messages) {
			const children = messages.filter((m) => m.parent === message.id).map((m) => m.id);

			expect(message.children).toEqual(children);
		}
	});
});
