<script lang="ts" module>
	import { assistantWithStatsMessage, noopChatActions, seedChatStory } from './fixtures';
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import ChatMessage from '#lib/components/app/chat/ChatMessages/ChatMessage/ChatMessage.svelte';

	const { Story } = defineMeta({
		component: ChatMessage,
		tags: ['!dev'],
		title: 'Llama Chat/Chat/ChatMessages/ChatMessage/Accessibility'
	});
</script>

<!-- The model badge has a fill, which takes contrast from its text. -->
<Story
	args={{
		chatActions: noopChatActions,
		isLastAssistantMessage: true,
		message: assistantWithStatsMessage
	}}
	beforeEach={() => seedChatStory()}
	name="ModelBadgeContrast"
	parameters={{
		a11y: { options: { runOnly: ['color-contrast'] }, test: 'error' },
		colorScheme: 'light'
	}}
	play={async ({ canvas }) => {
		await canvas.findByRole('button', { name: /Qwen|Llama|gemma|gpt/i });
	}}
/>
