<script lang="ts">
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import ModelsManagerModelDrawer from '#lib/components/app/models/ModelsManager/ModelsManagerModelDrawer.svelte';
	import ModelsSelector from '#lib/components/app/models/ModelsSelector/ModelsSelector.svelte';

	interface Props {
		/** The selector of the chat form, not that of a message. */
		useGlobalSelection?: boolean;
	}

	let { useGlobalSelection = true }: Props = $props();
</script>

<Tooltip.Provider>
	<ModelsSelector {useGlobalSelection} />

	<ModelsManagerModelDrawer />
</Tooltip.Provider>
