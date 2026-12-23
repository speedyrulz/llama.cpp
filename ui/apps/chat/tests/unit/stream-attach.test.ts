import { ErrorDialogType, MessageRole } from '#lib/enums/index.ts';
import { ChatService } from '#lib/services/chat.service.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { chatStore } from '#lib/stores/chat/index.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import type { DatabaseConversation, DatabaseMessage } from '#lib/types/database.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const CONV = 'conv-1';
const message = (id: string, role: MessageRole, content: string) =>
	({ children: [], content, convId: CONV, id, role }) as unknown as DatabaseMessage;
const text = (content: string) => ({ choices: [{ delta: { content } }] });

// reopens the conversation while the server still runs a session that replays `events`
async function attach(messages: DatabaseMessage[], events: (object | string)[]) {
	const body = events
		.map((e) => `data: ${typeof e === 'string' ? e : JSON.stringify(e)}\n\n`)
		.join('');
	const update = vi.spyOn(DatabaseService, 'updateMessage').mockResolvedValue();

	vi.spyOn(DatabaseService, 'getConversationMessages').mockResolvedValue(messages);
	vi.spyOn(ChatService, 'lookupStreamSessions').mockResolvedValue([
		{
			completed_at: 0,
			conversation_id: CONV,
			is_done: false,
			started_at: 1,
			total_bytes: body.length
		}
	]);
	vi.spyOn(ChatService, 'fetchStreamReplay').mockResolvedValue(new Response(body));
	vi.spyOn(conversationsStore, 'activeConversation', 'get').mockReturnValue({
		id: CONV
	} as DatabaseConversation);
	await chatStore.discoverActiveStream(CONV);
	await vi.waitFor(() => expect(chatStore.chatStreamingStates.has(CONV)).toBe(false));

	return update;
}

describe('attach to a running server stream', () => {
	beforeEach(() => {
		const store = new Map<string, string>();

		vi.stubGlobal('localStorage', {
			getItem: (k: string) => store.get(k) ?? null,
			removeItem: (k: string) => store.delete(k),
			setItem: (k: string, v: string) => store.set(k, v)
		});
	});

	afterEach(() => {
		chatStore.dismissErrorDialog();
		vi.restoreAllMocks();
		vi.unstubAllGlobals();
	});

	it('keeps the text and shows the error when the generation fails', async () => {
		const messages = [
			message('u1', MessageRole.USER, 'q'),
			message('a1', MessageRole.ASSISTANT, '')
		];
		const update = await attach(messages, [
			text('partial'),
			{ error: { code: 500, message: 'boom' } }
		]);

		expect(update).toHaveBeenCalledOnce();
		expect(update).toHaveBeenCalledWith('a1', expect.objectContaining({ content: 'partial' }));
		expect(chatStore.errorDialogState).toMatchObject({
			message: 'boom',
			type: ErrorDialogType.SERVER
		});
	});

	it('leaves the message alone when the lost stream can still be replayed', async () => {
		vi.spyOn(ChatService, 'resumeStream').mockResolvedValue(new Response(null, { status: 404 }));

		const messages = [
			message('u1', MessageRole.USER, 'q'),
			message('a1', MessageRole.ASSISTANT, '')
		];
		const update = await attach(messages, [text('partial')]);

		expect(update).not.toHaveBeenCalled();
		expect(ChatService.getStreamState(CONV)).not.toBeNull();
	});
});
