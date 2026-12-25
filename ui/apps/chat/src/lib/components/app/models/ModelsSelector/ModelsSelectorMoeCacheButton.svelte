<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { MOE_CACHE_TITLE } from '#lib/constants/index.ts';
	import { MoeCacheState } from '#lib/enums/index.ts';
	import { modelsStore, serverStore, uiStore } from '#lib/stores/index.ts';

	// a lone server has no model menu on a desktop, which is the way to the panel behind a router
	let modelId = $derived(modelsStore.models[0]?.id);
	let isShown = $derived(
		!serverStore.isRouterMode &&
			serverStore.props?.endpoint_moe_cache === true &&
			serverStore.props.moe_cache?.state !== MoeCacheState.DISABLED
	);
</script>

{#if isShown && modelId}
	<Button
		aria-haspopup="dialog"
		class="h-6 rounded-sm bg-transparent px-1.5 py-0 text-body-sm font-normal text-muted-foreground backdrop-blur-none! hover:bg-muted-foreground/15"
		onclick={() => uiStore.openModelDetails(modelId)}
		variant="ghost"
	>
		{MOE_CACHE_TITLE}
	</Button>
{/if}
