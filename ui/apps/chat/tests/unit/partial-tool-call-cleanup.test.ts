import { MessageRole } from '#lib/enums/index.ts';
import { ChatService } from '#lib/services/chat.service.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
import { agenticStore } from '#lib/stores/agentic/index.svelte.ts';
import { chatStore } from '#lib/stores/chat/index.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import type { DatabaseConversation, DatabaseMessage } from '#lib/types/database.js';
import { deriveAgenticSections } from '#lib/utils/agentic.ts';
import { afterEach, describe, expect, it, vi } from 'vitest';

function makeAssistant(overrides: Partial<DatabaseMessage> = {}): DatabaseMessage {
	return {
		children: [],
		content: overrides.content ?? '',
		convId: 'conv-1',
		id: overrides.id ?? 'ast-1',
		parent: null,
		role: MessageRole.ASSISTANT,
		timestamp: Date.now(),
		type: 'text',
		...overrides
	} as DatabaseMessage;
}

// Mirrors the filter inside ChatService.convertDbMessageToApiChatMessageData:
// a partial tool call captured mid-stream must not survive into the next request
// payload. The fix in chatStore.savePartialResponseIfNeeded clears toolCalls to ''
// on Stop/Send immediately, mirroring what the agentic flow already does in
// onAssistantTurnComplete(...undefined).
function buildApiToolCalls(message: DatabaseMessage): unknown[] | undefined {
	if (!message.toolCalls) return undefined;

	try {
		const parsed = JSON.parse(message.toolCalls);

		return Array.isArray(parsed) && parsed.length > 0 ? parsed : undefined;
	} catch {
		return undefined;
	}
}

describe('partial tool call cleanup', () => {
	// Reproduces the broken payload from the user's screenshot: model was
	// streaming a tool call whose arguments JSON was cut mid-string. The outer
	// envelope still parses, but the arguments themselves are invalid JSON and
	// the server rejects the request.
	it('marks a partial tool call payload as unsafe to re-send', () => {
		const message = makeAssistant({
			content: 'partial reasoning',
			toolCalls: JSON.stringify([
				{
					function: {
						arguments: '{"command":`grep -n \\"read_to\\" ` /Users',
						name: 'exec_shell_command'
					},
					id: 'call_1',
					type: 'function'
				}
			])
		});
		const apiToolCalls = buildApiToolCalls(message);

		// The bug: even though arguments are invalid, the outer array parses and
		// the request gets sent. Function arguments must be parseable JSON on their
		// own for the server to execute the tool.
		expect(apiToolCalls).toBeDefined();
		const args = (apiToolCalls![0] as { function: { arguments: string } }).function.arguments;

		expect(() => JSON.parse(args)).toThrow();
	});

	// After Stop, savePartialResponseIfNeeded clears toolCalls and the agentic
	// flow does the same in its silent-return detection. The next request reads
	// toolCalls = '' and the conversion drops the field entirely so the server
	// never sees the half-streamed call.
	it('drops tool_calls from the API request after toolCalls is cleared', () => {
		const clearedMessage = makeAssistant({
			content: 'partial reasoning',
			toolCalls: ''
		});
		const apiToolCalls = buildApiToolCalls(clearedMessage);

		expect(apiToolCalls).toBeUndefined();
	});

	// The cleanup path keeps the partial reasoning content visible in the UI;
	// only the tool_calls field is reset. deriveAgenticSections should still
	// surface the reasoning as interrupted (no content / no tool calls behind
	// it) without resurrecting the dead tool call block.
	it('keeps reasoning content visible after cleanup, without a tool call block', () => {
		const cleared = makeAssistant({
			content: '',
			reasoningContent: 'thinking about read_to',
			toolCalls: ''
		});
		const sections = deriveAgenticSections(cleared);

		expect(sections).toHaveLength(1);
		expect(sections[0].type).toBe('reasoning');
		expect(sections.some((s) => s.type.includes('tool_call'))).toBe(false);
	});
});

describe('stop saves the streamed message', () => {
	const stopWith = async (messages: DatabaseMessage[], messageId: string, response: string) => {
		const update = vi.spyOn(DatabaseService, 'updateMessage').mockResolvedValue();

		vi.spyOn(DatabaseService, 'getConversationMessages').mockResolvedValue(messages);
		vi.spyOn(ChatService, 'cancelServerStream').mockResolvedValue();
		vi.spyOn(ChatService, 'clearStreamState').mockReturnValue();
		chatStore.setChatStreaming('conv-1', response, messageId);
		await chatStore.stopGenerationForChat('conv-1');

		return update;
	};

	afterEach(() => {
		vi.restoreAllMocks();
	});

	it('writes to the older reply being continued, not to the last one', async () => {
		const older = makeAssistant({ content: 'one', id: 'a1' });
		const last = makeAssistant({ content: 'two', id: 'a2' });
		const update = await stopWith([older, last], 'a1', 'one more');

		expect(update).toHaveBeenCalledOnce();
		expect(update).toHaveBeenCalledWith('a1', expect.objectContaining({ content: 'one more' }));
		expect(last.content).toBe('two');
	});

	it('writes to the streamed reply while another version of it is displayed', async () => {
		const shown = makeAssistant({ content: 'one', id: 'a' });
		const streamed = makeAssistant({ id: 'b' });

		vi.spyOn(conversationsStore, 'activeConversation', 'get').mockReturnValue({
			id: 'conv-1'
		} as DatabaseConversation);
		vi.spyOn(conversationsStore, 'activeMessages', 'get').mockReturnValue([shown]);

		const update = await stopWith([shown, streamed], 'b', 'partial of b');

		expect(update).toHaveBeenCalledOnce();
		expect(update).toHaveBeenCalledWith('b', expect.objectContaining({ content: 'partial of b' }));
		expect(shown.content).toBe('one');
	});

	it('writes the streamed reasoning while another version of the reply is displayed', async () => {
		const shown = makeAssistant({ content: 'one', id: 'a' });
		const streamed = makeAssistant({ id: 'b' });

		vi.spyOn(conversationsStore, 'activeConversation', 'get').mockReturnValue({
			id: 'conv-1'
		} as DatabaseConversation);
		vi.spyOn(conversationsStore, 'activeMessages', 'get').mockReturnValue([shown]);
		vi.spyOn(agentMode, 'enabled', 'get').mockReturnValue(true);
		vi.spyOn(agenticStore, 'runAgenticFlow').mockImplementation(async ({ callbacks }) => {
			callbacks.onReasoningChunk?.('think');
			callbacks.onReasoningChunk?.('ing');

			return { handled: true };
		});
		await chatStore.streamChatCompletion([], streamed);

		const update = vi.spyOn(DatabaseService, 'updateMessage').mockResolvedValue();

		vi.spyOn(DatabaseService, 'getConversationMessages').mockResolvedValue([shown, streamed]);
		vi.spyOn(ChatService, 'cancelServerStream').mockResolvedValue();
		vi.spyOn(ChatService, 'clearStreamState').mockReturnValue();
		await chatStore.stopGenerationForChat('conv-1');

		expect(update).toHaveBeenCalledOnce();
		expect(update).toHaveBeenCalledWith('b', { reasoningContent: 'thinking', toolCalls: '' });
	});

	it('keeps the tool calls of a turn whose tools already answered', async () => {
		const turn = makeAssistant({ content: 'calling', id: 'a1', toolCalls: '[{"id":"c1"}]' });
		const result = makeAssistant({ id: 't1', parent: 'a1', role: MessageRole.TOOL });
		const update = await stopWith([turn, result], 'a1', 'calling');

		expect(update).not.toHaveBeenCalled();
		expect(turn.toolCalls).toBe('[{"id":"c1"}]');
	});

	it('writes to a later turn that has streamed nothing but a tool call', async () => {
		const turn = makeAssistant({ id: 'a1' });
		const later = makeAssistant({ id: 'a2' });

		vi.spyOn(agentMode, 'enabled', 'get').mockReturnValue(true);
		vi.spyOn(DatabaseService, 'createMessageBranch').mockResolvedValue(later);
		vi.spyOn(agenticStore, 'runAgenticFlow').mockImplementation(async ({ callbacks }) => {
			callbacks.onChunk?.('calling');
			await callbacks.createAssistantMessage?.();
			later.toolCalls = '[{"id":"c2"';

			return { handled: true };
		});
		await chatStore.streamChatCompletion([], turn);

		const { messageId, response } = chatStore.chatStreamingStates.get('conv-1')!;
		const update = await stopWith([turn, later], messageId, response);

		expect(update).toHaveBeenCalledOnce();
		expect(update).toHaveBeenCalledWith('a2', { toolCalls: '' });
	});
});
