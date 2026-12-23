import { ChatService } from '#lib/services/chat.service.ts';
import { describe, expect, it, vi } from 'vitest';

// a streamed answer of one text delta, the chunk that ends it saying why
function answer(finishReason: string): Response {
	const chunks = [
		{ choices: [{ delta: { content: 'part' }, finish_reason: null }] },
		{ choices: [{ delta: {}, finish_reason: finishReason }] }
	];
	const body = chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join('') + 'data: [DONE]\n\n';

	return new Response(body, { headers: { 'content-type': 'text/event-stream' } });
}

describe('ChatService stream end', () => {
	it('tells why the model stopped, length once the output limit cut the answer', async () => {
		const reasons: (string | undefined)[] = [];

		for (const finish of ['length', 'stop']) {
			await ChatService.handleStreamResponse(
				answer(finish),
				undefined,
				(_content, _reasoning, _timings, _toolCalls, finishReason) => reasons.push(finishReason)
			);
		}

		expect(reasons).toEqual(['length', 'stop']);
	});
});

describe('ChatService stream error', () => {
	it('reports the error the server sent mid-stream, once', async () => {
		const error = { code: 400, message: 'too long', n_ctx: 256, n_prompt_tokens: 300 };
		const chunks = [{ choices: [{ delta: { content: 'part' } }] }, { error }];
		const body = chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join('');
		const onError = vi.fn();
		const onComplete = vi.fn();

		let text = '';

		await ChatService.handleStreamResponse(
			new Response(body),
			(chunk) => (text += chunk),
			onComplete,
			onError
		);

		expect(text).toBe('part');
		expect(onComplete).not.toHaveBeenCalled();
		expect(onError).toHaveBeenCalledOnce();
		expect(onError.mock.calls[0][0]).toMatchObject({
			contextInfo: { n_ctx: 256, n_prompt_tokens: 300 },
			message: 'too long'
		});
	});
});
