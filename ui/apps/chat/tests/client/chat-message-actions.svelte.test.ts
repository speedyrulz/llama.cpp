// A reply that called tools is several messages shown as one. Its actions work on the message the
// user means: an edit on the answer text alone, a fork on everything up to the last step.

import {
	agenticToolMessages,
	assistantWithReasoningMessage,
	assistantWithToolCallsMessage,
	noopChatActions,
	seedChatStory
} from '../stories/chat/messages/fixtures';
import ChatMessageTestWrapper from './components/ChatMessageTestWrapper.svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

const finalTurn = agenticToolMessages.at(-1)!;

let restore: () => void;

beforeEach(() => {
	restore = seedChatStory();
});

afterEach(() => restore());

describe('editing a reply', () => {
	it('puts only the answer of a reply with reasoning in the box', async () => {
		const editWithReplacement = vi.fn();
		const message = assistantWithReasoningMessage;
		const screen = render(ChatMessageTestWrapper, {
			chatActions: { ...noopChatActions, editWithReplacement },
			message
		});

		await screen.getByRole('button', { name: 'Edit' }).click();
		await expect.element(screen.getByText('Branch conversation after edit')).toBeVisible();
		await screen.getByRole('button', { name: 'Send' }).click();

		await vi.waitFor(() => expect(editWithReplacement).toHaveBeenCalled());
		expect(editWithReplacement).toHaveBeenCalledWith(message, message.content, false);
	});

	it('edits the final answer of a reply that called tools', async () => {
		const editWithReplacement = vi.fn();
		const screen = render(ChatMessageTestWrapper, {
			chatActions: { ...noopChatActions, editWithReplacement },
			message: assistantWithToolCallsMessage,
			toolMessages: agenticToolMessages
		});

		await screen.getByRole('button', { name: 'Edit' }).click();
		await expect.element(screen.getByRole('button', { name: 'Cancel' })).toBeVisible();
		// a branch would lose the tool results
		expect(screen.getByText('Branch conversation after edit').query()).toBeNull();
		await screen.getByRole('button', { name: 'Send' }).click();

		await vi.waitFor(() => expect(editWithReplacement).toHaveBeenCalled());
		expect(editWithReplacement).toHaveBeenCalledWith(finalTurn, finalTurn.content, false);
	});
});

describe('forking a reply', () => {
	it('copies a reply that called tools up to its last step', async () => {
		const forkConversation = vi.fn();
		const screen = render(ChatMessageTestWrapper, {
			chatActions: { ...noopChatActions, forkConversation },
			message: assistantWithToolCallsMessage,
			toolMessages: agenticToolMessages
		});

		await screen.getByRole('button', { name: /^Fork/ }).click();
		await screen.getByRole('alertdialog').getByRole('button', { name: /^Fork/ }).click();

		expect(forkConversation).toHaveBeenCalledWith(finalTurn, expect.anything());
	});
});
