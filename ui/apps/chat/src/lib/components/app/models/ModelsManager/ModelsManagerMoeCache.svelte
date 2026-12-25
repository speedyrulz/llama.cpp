<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Label } from '@ggml-org/llama-ui/ui/label';
	import { Loader2 } from '@lucide/svelte';
	import {
		HTTP_STATUS,
		MOE_CACHE_DESCRIPTION,
		MOE_CACHE_EXPERTS_LABEL,
		MOE_CACHE_HINTS,
		MOE_CACHE_HIT_RATE_LABEL,
		MOE_CACHE_LABELS,
		MOE_CACHE_MAX_MIB,
		MOE_CACHE_MESSAGES,
		MOE_CACHE_NO_LOOKUPS_LABEL,
		MOE_CACHE_POLL_MS,
		MOE_CACHE_SIZE_LABEL,
		MOE_CACHE_SLEEPING_LABEL,
		MOE_CACHE_STATE_LABELS,
		MOE_CACHE_TITLE
	} from '#lib/constants/index.ts';
	import { MoeCacheAction, MoeCacheState } from '#lib/enums/index.ts';
	import { MoeCacheService } from '#lib/services/index.ts';
	import { modelsStore, serverStore } from '#lib/stores/index.ts';
	import type {
		ApiLlamaCppServerProps,
		MoeCacheActionResult,
		MoeCacheStatus
	} from '#lib/types/index.ts';
	import { formatNumber } from '#lib/utils/formatters.ts';
	import { ApiError } from '#lib/utils/index.ts';
	import { untrack } from 'svelte';

	interface Props {
		model: string;
	}

	let { model }: Props = $props();

	const uid = $props.id();

	// a lone server describes its one model in the global /props
	let isRunning = $derived(!serverStore.isRouterMode || modelsStore.isModelRunning(model));
	let serverProps: ApiLlamaCppServerProps | null = $derived.by(() => {
		if (!serverStore.isRouterMode) return serverStore.props;

		void modelsStore.props.cacheVersion;

		return modelsStore.props.getModelProps(model);
	});

	let status = $state<MoeCacheStatus | null>(null);
	let readError = $state<string | null>(null);
	// the model was loaded again without the endpoint since its props were read
	let isGone = $state(false);
	let isTabHidden = $state(globalThis.document?.hidden ?? false);
	let running = $state<MoeCacheAction | null>(null);
	let result = $state<{ ok: boolean; text: string } | null>(null);
	let size = $state<number | null | undefined>(null);

	let info = $derived(status?.moe_cache ?? serverProps?.moe_cache ?? null);
	let isShown = $derived(
		isRunning &&
			!isGone &&
			serverProps?.endpoint_moe_cache === true &&
			info !== null &&
			info.state !== MoeCacheState.DISABLED
	);
	let stats = $derived(status?.stats ?? null);
	let isSleeping = $derived(status?.is_sleeping ?? false);
	let isReleased = $derived(info?.state === MoeCacheState.RELEASED && !isSleeping);
	let hasFile = $derived(status?.has_file ?? false);
	// nothing to act on before the first answer, and one change at a time
	let isBlocked = $derived(status === null || running !== null || isSleeping);

	let lookups = $derived(stats ? stats.hits + stats.misses : 0);
	let hitRate = $derived(
		stats && lookups > 0
			? MOE_CACHE_HIT_RATE_LABEL(
					((100 * stats.hits) / lookups).toFixed(1),
					formatNumber(stats.hits),
					formatNumber(lookups)
				)
			: MOE_CACHE_NO_LOOKUPS_LABEL
	);

	let isSizeValid = $derived(
		typeof size === 'number' && Number.isInteger(size) && size >= 1 && size <= MOE_CACHE_MAX_MIB
	);
	let isSizeEmpty = $derived(size === null || size === undefined);

	let lamp = $derived(
		isSleeping || isReleased ? 'status-lamp orb-warning' : 'status-lamp orb-success'
	);
	let stateLabel = $derived(
		isSleeping
			? MOE_CACHE_SLEEPING_LABEL
			: MOE_CACHE_STATE_LABELS[info?.state ?? MoeCacheState.ACTIVE]
	);
	let hint = $derived(
		isSleeping ? MOE_CACHE_HINTS.SLEEPING : isReleased ? MOE_CACHE_HINTS.RELEASED : null
	);

	// the props of a model leave their cache after a while
	$effect(() => {
		if (serverStore.isRouterMode && isRunning && serverProps === null) {
			untrack(() => void modelsStore.props.fetchModelProps(model));
		}
	});

	// a model that is loaded again starts over
	$effect(() => {
		if (!isRunning) return;

		status = null;
		readError = null;
		isGone = false;
		result = null;
	});

	// a change pauses the polling, so an older answer never replaces its result
	let isPolling = $derived(isShown && !isTabHidden && running === null && readError === null);

	$effect(() => {
		if (!isPolling) return;

		const polled = model;

		let stopped = false;
		let timer: ReturnType<typeof setTimeout> | undefined;

		async function poll(): Promise<void> {
			try {
				const next = await MoeCacheService.getStatus(polled);

				if (stopped) return;

				status = next;

				// "restored" is not true anymore
				if (next.is_sleeping && result?.ok) result = null;

				timer = setTimeout(() => void poll(), MOE_CACHE_POLL_MS);
			} catch (error) {
				if (stopped) return;

				if (error instanceof ApiError && error.status === HTTP_STATUS.NOT_IMPLEMENTED) {
					isGone = true;
				} else {
					readError = MOE_CACHE_MESSAGES.READ_FAILED(messageOf(error));
				}
			}
		}

		void poll();

		return () => {
			stopped = true;
			clearTimeout(timer);
		};
	});

	function messageOf(error: unknown): string {
		return error instanceof Error ? error.message : String(error);
	}

	function describe(
		action: MoeCacheAction,
		{ applied, moe_cache, ok }: MoeCacheActionResult,
		wasReleased: boolean
	): string {
		const mib = formatNumber(moe_cache.configured_mib);
		const released = moe_cache.state === MoeCacheState.RELEASED;

		switch (action) {
			case MoeCacheAction.RESIZE:
				if (ok) {
					return released ? MOE_CACHE_MESSAGES.RESIZED_LATER(mib) : MOE_CACHE_MESSAGES.RESIZED(mib);
				}

				if (!applied) return MOE_CACHE_MESSAGES.RESIZE_SLEEPING;

				return released && !wasReleased
					? MOE_CACHE_MESSAGES.RESIZE_RELEASED
					: MOE_CACHE_MESSAGES.RESIZE_FAILED(mib);
			case MoeCacheAction.SAVE:
				return ok ? MOE_CACHE_MESSAGES.SAVED : MOE_CACHE_MESSAGES.SAVE_FAILED;
			default:
				return ok ? MOE_CACHE_MESSAGES.RESTORED : MOE_CACHE_MESSAGES.RESTORE_FAILED;
		}
	}

	async function run(action: MoeCacheAction, sizeMib?: number): Promise<void> {
		const wasReleased = isReleased;

		running = action;
		result = null;

		try {
			const answer = await MoeCacheService.run(model, action, sizeMib);

			// the counters of before the change are not those of the new cache
			if (status && action !== MoeCacheAction.SAVE) {
				status = { ...status, moe_cache: answer.moe_cache, stats: null };
			}

			if (answer.ok && action === MoeCacheAction.RESIZE) size = null;

			result = { ok: answer.ok, text: describe(action, answer, wasReleased) };
		} catch (error) {
			result = { ok: false, text: MOE_CACHE_MESSAGES.REQUEST_FAILED(messageOf(error)) };
		} finally {
			running = null;
		}
	}

	function handleResize(event: SubmitEvent): void {
		event.preventDefault();

		if (isBlocked || !isSizeValid) return;

		void run(MoeCacheAction.RESIZE, size as number);
	}
</script>

<svelte:document onvisibilitychange={() => (isTabHidden = document.hidden)} />

{#if isShown && info}
	<section aria-labelledby="{uid}-title" class="mb-2 border-b border-divider pb-4">
		<h3 class="text-label" id="{uid}-title">{MOE_CACHE_TITLE}</h3>

		<p class="pt-1 text-caption text-muted-foreground">{MOE_CACHE_DESCRIPTION}</p>

		<dl class="pt-1">
			<div class="flex items-center gap-3 border-b border-divider py-2.5">
				<dt class="text-body-sm text-muted-foreground">{MOE_CACHE_LABELS.STATE}</dt>

				<dd class="ml-auto flex items-center gap-1.5 text-body-sm">
					<span class="size-2 shrink-0 rounded-full {lamp}"></span>

					{stateLabel}
				</dd>
			</div>

			<div class="flex items-center gap-3 border-b border-divider py-2.5">
				<dt class="text-body-sm text-muted-foreground">{MOE_CACHE_LABELS.SIZE}</dt>

				<dd class="ml-auto text-body-sm tabular-nums">
					{MOE_CACHE_SIZE_LABEL(
						formatNumber(info.configured_mib),
						stats ? formatNumber(stats.size_mib) : null
					)}
				</dd>
			</div>

			{#if stats}
				<div class="border-b border-divider py-2.5">
					<div class="flex items-center gap-3">
						<dt class="text-body-sm text-muted-foreground" id="{uid}-experts">
							{MOE_CACHE_LABELS.EXPERTS}
						</dt>

						<dd class="ml-auto text-body-sm tabular-nums">
							{MOE_CACHE_EXPERTS_LABEL(formatNumber(stats.slots_used), formatNumber(stats.slots))}
						</dd>
					</div>

					{#if stats.slots > 0}
						<dd class="flex pt-2">
							<meter
								aria-labelledby="{uid}-experts"
								class="moe-cache-meter h-1 w-full"
								max={stats.slots}
								value={stats.slots_used}
							>
								{MOE_CACHE_EXPERTS_LABEL(formatNumber(stats.slots_used), formatNumber(stats.slots))}
							</meter>
						</dd>
					{/if}
				</div>

				<div class="flex items-center gap-3 py-2.5">
					<dt class="shrink-0 text-body-sm text-muted-foreground">{MOE_CACHE_LABELS.HIT_RATE}</dt>

					<dd class="ml-auto text-right text-body-sm tabular-nums">{hitRate}</dd>
				</div>
			{/if}
		</dl>

		{#if hint}
			<p class="pt-2.5 text-caption text-muted-foreground">{hint}</p>
		{/if}

		{#if readError}
			<div class="flex items-center gap-3 py-2.5" role="alert">
				<p class="min-w-0 flex-1 text-caption text-fg-danger">{readError}</p>

				<Button onclick={() => (readError = null)} size="sm" variant="outline">
					{MOE_CACHE_LABELS.RETRY}
				</Button>
			</div>
		{/if}

		<form class="pt-2" novalidate onsubmit={handleResize}>
			<Label for="{uid}-size">{MOE_CACHE_LABELS.SIZE_INPUT}</Label>

			<div class="flex items-center gap-2 pt-1.5">
				<Input
					bind:value={size}
					aria-describedby="{uid}-size-hint"
					aria-invalid={!isSizeEmpty && !isSizeValid}
					class="flex-1"
					disabled={isSleeping}
					id="{uid}-size"
					inputmode="numeric"
					max={MOE_CACHE_MAX_MIB}
					min="1"
					placeholder={String(info.configured_mib)}
					step="1"
					type="number"
				/>

				<Button disabled={isBlocked || !isSizeValid} type="submit" variant="outline">
					{#if running === MoeCacheAction.RESIZE}
						<Loader2 class="size-icon-md animate-spin" />
					{/if}

					{MOE_CACHE_LABELS.RESIZE}
				</Button>
			</div>

			<p class="pt-1.5 text-caption text-muted-foreground" id="{uid}-size-hint">
				{MOE_CACHE_HINTS.RESIZE}
			</p>
		</form>

		<!-- always in the page, a screen reader only reads what changes in it -->
		<p
			class={['text-caption', result && 'pt-2', result && !result.ok ? 'text-fg-danger' : '']}
			role="status"
		>
			{result?.text ?? ''}
		</p>

		<div class="flex flex-wrap gap-2 pt-3">
			{#if isReleased}
				<Button
					disabled={isBlocked}
					onclick={() => void run(MoeCacheAction.RESTORE)}
					size="sm"
					variant="outline"
				>
					{#if running === MoeCacheAction.RESTORE}
						<Loader2 class="size-icon-md animate-spin" />
					{/if}

					{MOE_CACHE_LABELS.RESTORE}
				</Button>
			{/if}

			<Button
				aria-describedby="{uid}-save-hint"
				disabled={isBlocked || !hasFile}
				onclick={() => void run(MoeCacheAction.SAVE)}
				size="sm"
				variant="outline"
			>
				{#if running === MoeCacheAction.SAVE}
					<Loader2 class="size-icon-md animate-spin" />
				{/if}

				{MOE_CACHE_LABELS.SAVE}
			</Button>
		</div>

		<p class="pt-1.5 text-caption text-muted-foreground" id="{uid}-save-hint">
			{status && !hasFile ? MOE_CACHE_HINTS.SAVE_NO_FILE : MOE_CACHE_HINTS.SAVE}
		</p>
	</section>
{/if}

<style>
	/* the browser's own meter is a coloured gauge, this one is a quiet bar as the download's */
	.moe-cache-meter {
		appearance: none;
		border: 0;
		border-radius: 9999px;
		background: var(--surface-muted);
		overflow: hidden;
	}

	.moe-cache-meter::-webkit-meter-inner-element {
		display: block;
	}

	.moe-cache-meter::-webkit-meter-bar {
		height: 100%;
		border: 0;
		border-radius: 9999px;
		background: var(--surface-muted);
	}

	.moe-cache-meter::-webkit-meter-optimum-value {
		border-radius: 9999px;
		background: var(--action-primary);
	}

	.moe-cache-meter::-moz-meter-bar {
		border-radius: 9999px;
		background: var(--action-primary);
	}
</style>
