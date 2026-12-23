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

// displays `messages` while the chat request answers with `response`
function serve(messages: DatabaseMessage[], response: () => Promise<Response>) {
	vi.spyOn(conversationsStore, 'activeMessages', 'get').mockReturnValue(messages);
	vi.spyOn(conversationsStore, 'activeConversation', 'get').mockReturnValue({
		id: CONV
	} as DatabaseConversation);
	vi.spyOn(DatabaseService, 'getConversationMessages').mockResolvedValue(messages);
	vi.spyOn(DatabaseService, 'updateMessage').mockImplementation(async (id, updates) => {
		Object.assign(messages.find((m) => m.id === id)!, updates);
	});
	vi.stubGlobal('fetch', vi.fn(response));
}

// the request is cut by a reload, which leaves the state it persisted
async function continueAndReload(messages: DatabaseMessage[], id: string) {
	serve(messages, () => Promise.reject(new DOMException('', 'AbortError')));
	await chatStore.continueAssistantMessage(id);
	chatStore.setChatLoading(CONV, false);
	chatStore.clearChatStreaming(CONV);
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

	it('appends to the older reply that was being continued', async () => {
		const messages = [
			message('u1', MessageRole.USER, 'q1'),
			message('a1', MessageRole.ASSISTANT, 'ONE'),
			message('u2', MessageRole.USER, 'q2'),
			message('a2', MessageRole.ASSISTANT, 'TWO')
		];

		await continueAndReload(messages, 'a1');

		const update = await attach(messages, [text(' more'), '[DONE]']);

		expect(update).toHaveBeenCalledOnce();
		expect(update).toHaveBeenCalledWith('a1', expect.objectContaining({ content: 'ONE more' }));

		// the next plain request fills the newest reply again
		await ChatService.sendMessage([], { stream: true }, CONV);
		expect(ChatService.getStreamState(CONV)!.messageId).toBeNull();
	});

	it('does not replay a lost reply into another one whose continue never reached the server', async () => {
		const messages = [
			message('u1', MessageRole.USER, 'q1'),
			message('a1', MessageRole.ASSISTANT, 'ONE'),
			message('u2', MessageRole.USER, 'q2'),
			message('a2', MessageRole.ASSISTANT, '')
		];

		// the stream of a2 is lost, then Continue is pressed on a1 while the connection is down
		ChatService.saveStreamState(CONV, 0, null, null);
		serve(messages, () => Promise.reject(new TypeError('Failed to fetch')));
		await chatStore.continueAssistantMessage('a1');

		const update = await attach(messages, [text('two'), '[DONE]']);

		expect(update).toHaveBeenLastCalledWith('a2', expect.objectContaining({ content: 'two' }));
		expect(messages[1].content).toBe('ONE');
	});

	it('still resumes a lost continue after a second one that never reached the server', async () => {
		const messages = [
			message('u1', MessageRole.USER, 'q1'),
			message('a1', MessageRole.ASSISTANT, 'ONE'),
			message('u2', MessageRole.USER, 'q2'),
			message('a2', MessageRole.ASSISTANT, 'TWO')
		];

		await continueAndReload(messages, 'a1');
		serve(messages, () => Promise.reject(new TypeError('Failed to fetch')));
		await chatStore.continueAssistantMessage('a1');

		const update = await attach(messages, [text(' more'), '[DONE]']);

		expect(update).toHaveBeenLastCalledWith('a1', expect.objectContaining({ content: 'ONE more' }));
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

	it('keeps the reasoning of a continued reply that has no text yet', async () => {
		const messages = [
			message('u1', MessageRole.USER, 'q'),
			{ ...message('a1', MessageRole.ASSISTANT, ''), reasoningContent: 'OLD' }
		];

		await continueAndReload(messages, 'a1');

		const update = await attach(messages, [
			{ choices: [{ delta: { reasoning_content: ' NEW' } }] },
			text('answer'),
			'[DONE]'
		]);

		expect(update).toHaveBeenLastCalledWith(
			'a1',
			expect.objectContaining({ content: 'answer', reasoningContent: 'OLD NEW' })
		);
	});

	it('does not attach when stopped while the replay is requested', async () => {
		const messages = [
			message('u1', MessageRole.USER, 'q'),
			message('a1', MessageRole.ASSISTANT, 'Hello')
		];

		serve(messages, async () => new Response());
		vi.spyOn(ChatService, 'lookupStreamSessions').mockResolvedValue([
			{ completed_at: 0, conversation_id: CONV, is_done: false, started_at: 1, total_bytes: 9 }
		]);

		let answer!: (response: Response) => void;

		const replay = vi
			.spyOn(ChatService, 'fetchStreamReplay')
			.mockReturnValue(new Promise((resolve) => (answer = resolve)));
		const attached = chatStore.discoverActiveStream(CONV);

		await vi.waitFor(() => expect(replay).toHaveBeenCalled());
		await chatStore.stopGenerationForChat(CONV);
		expect(replay.mock.calls[0][1]!.aborted).toBe(true);
		answer(new Response(`data: ${JSON.stringify(text('Hello world'))}\n\ndata: [DONE]\n\n`));
		await attached;
		await new Promise((resolve) => setTimeout(resolve, 10));

		expect(messages[1].content).toBe('Hello');
		expect(chatStore.chatStreamingStates.has(CONV)).toBe(false);
		expect(chatStore.isChatLoadingInternal(CONV)).toBe(false);
	});
});
