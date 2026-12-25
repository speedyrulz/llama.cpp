<script lang="ts" module>
	import { installFakeMoeCache, MOE_CACHE_STATUS } from './moe-cache.fixtures';
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import ModelsManagerMoeCache from '#lib/components/app/models/ModelsManager/ModelsManagerMoeCache.svelte';

	const { Story } = defineMeta({
		component: ModelsManagerMoeCache,
		parameters: {
			layout: 'centered'
		},
		render: panel,
		title: 'Llama Chat/Models/ModelsManagerMoeCache'
	});

	const MODEL = 'org/Large-MoE-GGUF:Q4_K_M';
</script>

{#snippet panel()}
	<div class="w-96 bg-background p-4">
		<ModelsManagerMoeCache model={MODEL} />
	</div>
{/snippet}

<Story beforeEach={() => installFakeMoeCache(MOE_CACHE_STATUS.active)} name="Active" />

<!-- without --moe-cache-file, so there is nothing to save to -->
<Story beforeEach={() => installFakeMoeCache(MOE_CACHE_STATUS.released)} name="Released" />

<Story beforeEach={() => installFakeMoeCache(MOE_CACHE_STATUS.sleeping)} name="Sleeping" />
