<script lang="ts" module>
	import { installFakeMoeCache, MOE_CACHE_STATUS } from './moe-cache.fixtures';
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import ModelsManagerMoeCache from '#lib/components/app/models/ModelsManager/ModelsManagerMoeCache.svelte';
	import { MOE_CACHE_HINTS, MOE_CACHE_LABELS, MOE_CACHE_MESSAGES } from '#lib/constants/index.ts';
	import { expect, waitFor } from 'storybook/test';

	const { Story } = defineMeta({
		parameters: {
			layout: 'centered'
		},
		tags: ['!dev'],
		title: 'Llama Chat/Models/ModelsManagerMoeCache/Accessibility'
	});
</script>

<!-- The field and its hint read together, Enter resizes, and only the result is announced:
     the numbers that change every two seconds stay out of the live region. -->
<Story
	beforeEach={() => installFakeMoeCache(MOE_CACHE_STATUS.active)}
	name="KeyboardResize"
	play={async ({ canvas, userEvent }) => {
		const field = await canvas.findByLabelText(MOE_CACHE_LABELS.SIZE_INPUT);

		await expect(field).toHaveAccessibleDescription(MOE_CACHE_HINTS.RESIZE);
		await canvas.findByRole('meter', { name: MOE_CACHE_LABELS.EXPERTS });

		const status = canvas.getByRole('status');

		await expect(status.textContent?.trim()).toBe('');

		field.focus();
		await userEvent.keyboard('4096{Enter}');

		await waitFor(() => expect(status).toHaveTextContent(MOE_CACHE_MESSAGES.RESIZED('4,096')));
	}}
>
	<div class="w-96 bg-background p-4">
		<ModelsManagerMoeCache model="org/Large-MoE-GGUF:Q4_K_M" />
	</div>
</Story>

<!-- The readings are a description list a screen reader can follow. -->
<Story
	beforeEach={() => installFakeMoeCache(MOE_CACHE_STATUS.active)}
	name="ReadingsList"
	parameters={{
		a11y: { options: { runOnly: ['definition-list', 'dlitem'] }, test: 'error' }
	}}
	play={async ({ canvas }) => {
		await canvas.findByRole('meter', { name: MOE_CACHE_LABELS.EXPERTS });
	}}
>
	<div class="w-96 bg-background p-4">
		<ModelsManagerMoeCache model="org/Large-MoE-GGUF:Q4_K_M" />
	</div>
</Story>
