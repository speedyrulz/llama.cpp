<script lang="ts">
	import { MarkdownContent } from '#lib/components/app/index.ts';

	interface Props {
		readme: string | null;
	}

	let { readme }: Props = $props();
</script>

{#if readme}
	<!-- a card is text from strangers: paint containment keeps what it positions inside the section -->
	<section class="p-3 rounded-3xl bg-muted/60 elevated-control contain-paint">
		<MarkdownContent allowHtml class="prose-sm max-w-none" content={readme} />
	</section>
{/if}
