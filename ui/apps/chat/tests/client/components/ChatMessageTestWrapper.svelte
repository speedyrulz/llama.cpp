<script lang="ts">
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import ChatMessage from '#lib/components/app/chat/ChatMessages/ChatMessage/ChatMessage.svelte';
	import type { ComponentProps } from 'svelte';

	let props: ComponentProps<typeof ChatMessage> = $props();
</script>

<Tooltip.Provider>
	<ChatMessage {...props} />
</Tooltip.Provider>
