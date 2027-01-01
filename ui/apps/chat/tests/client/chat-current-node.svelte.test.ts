// The current node of a conversation picks the branch the chat shows. A stream moves it for its
// own conversation only, and memory and the database must agree on it when the stream stops.

import { MessageRole, MessageType } from '#lib/enums/index.ts';
import { ChatService } from '#lib/services/chat.service.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { chatStore } from '#lib/stores/chat/index.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import type { ExportedConversation } from '#lib/types/database.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

type StreamOptions = {
	onChunk?: (chunk: string) => void;
	onComplete?: (content?: string) => Promise<void>;
};

function makeSession(id: string): ExportedConversation {
	return {
		conv: { currNode: `${id}-user`, id, lastModified: 0, name: `Chat ${id}` },
		messages: [
			{
				children: [],
				content: 'hello',
				convId: id,
				id: `${id}-user`,
				parent: null,
				role: MessageRole.USER,
				timestamp: 0,
				type: MessageType.TEXT
			}
		]
	} as unknown as ExportedConversation;
}

/** Stands in for the server: the test drives the stream through the callbacks it returns. */
function holdStream(): Promise<StreamOptions & { end: () => void }> {
	return new Promise((started) => {
		vi.spyOn(ChatService, 'sendMessage').mockImplementation(
			(_messages, options) =>
				new Promise<void>((end) => started({ ...(options as StreamOptions), end }))
		);
	});
}

beforeEach(async () => {
	vi.spyOn(ChatService, 'cancelServerStream').mockResolvedValue();
	await DatabaseService.importConversations([makeSession('a'), makeSession('b')]);
});

afterEach(async () => {
	vi.restoreAllMocks();
	conversationsStore.activeConversation = null;
	conversationsStore.activeMessages = [];
	await DatabaseService.bulkDeleteConversations(['a', 'b']);
});

describe('current node of a streamed reply', () => {
	it('moves only in its own conversation when another one is open at the end', async () => {
		const stream = holdStream();

		await conversationsStore.loadConversation('a');
		const sent = chatStore.sendMessage('question');
		const { end, onChunk, onComplete } = await stream;

		onChunk?.('answer');
		await conversationsStore.loadConversation('b');
		await onComplete?.();
		end();
		await sent;

		const reply = (await DatabaseService.getConversationMessages('a')).find(
			(m) => m.content === 'answer'
		);

		expect(reply).toBeDefined();
		expect((await DatabaseService.getConversation('a'))?.currNode).toBe(reply?.id);
		expect((await DatabaseService.getConversation('b'))?.currNode).toBe('b-user');
		expect(conversationsStore.activeConversation?.currNode).toBe('b-user');
	});

	it('keeps a stopped reply in the chat after an edit', async () => {
		const stream = holdStream();

		await conversationsStore.loadConversation('a');
		const sent = chatStore.sendMessage('question');
		const { end, onChunk } = await stream;

		onChunk?.('half an ans');
		await chatStore.stopGenerationForChat('a');
		end();
		await sent;

		const reply = conversationsStore.activeMessages.at(-1)!;

		expect(reply.content).toBe('half an ans');

		await chatStore.editAssistantMessage(reply.id, 'edited', false);

		expect(conversationsStore.activeMessages.at(-1)).toMatchObject({
			content: 'edited',
			id: reply.id
		});
	});

	it('keeps a stopped reply to an edited question in the chat after an edit', async () => {
		const stream = holdStream();

		await conversationsStore.loadConversation('a');
		const sent = chatStore.editMessageWithBranching('a-user', 'hello again');
		const { end, onChunk } = await stream;

		onChunk?.('half an ans');
		await chatStore.stopGenerationForChat('a');
		end();
		await sent;

		const reply = conversationsStore.activeMessages.at(-1)!;

		expect(reply.content).toBe('half an ans');

		await chatStore.editAssistantMessage(reply.id, 'edited', false);

		expect(conversationsStore.activeMessages.at(-1)).toMatchObject({
			content: 'edited',
			id: reply.id
		});
	});

	it('keeps the reasoning of a reply in a branch made by an edit', async () => {
		await DatabaseService.createMessageBranch(
			{
				children: [],
				content: 'answer',
				convId: 'a',
				reasoningContent: 'thinking',
				role: MessageRole.ASSISTANT,
				timestamp: 1,
				toolCalls: '',
				type: MessageType.TEXT
			},
			'a-user'
		);
		await conversationsStore.loadConversation('a');

		const reply = conversationsStore.activeMessages.at(-1)!;

		await chatStore.editAssistantMessage(reply.id, 'edited', true);

		const branch = conversationsStore.activeMessages.at(-1)!;

		expect(branch.id).not.toBe(reply.id);
		expect(branch).toMatchObject({ content: 'edited', reasoningContent: 'thinking' });
	});
});
