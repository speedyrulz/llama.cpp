import { MoeCacheState } from '#lib/enums/index.ts';

/** How often the panel reads the counters while it is on screen */
export const MOE_CACHE_POLL_MS = 2000;

/** The largest size the server takes, in MiB */
export const MOE_CACHE_MAX_MIB = 2 ** 31 - 1;

export const MOE_CACHE_TITLE = 'MoE cache';
export const MOE_CACHE_DESCRIPTION =
	'Keeps the most used experts of the model in GPU memory, so it answers faster.';

export const MOE_CACHE_LABELS = {
	EXPERTS: 'Experts in the cache',
	HIT_RATE: 'Hit rate',
	RESIZE: 'Resize',
	RESTORE: 'Restore cache',
	RETRY: 'Try again',
	SAVE: 'Save cache state',
	SIZE: 'Size',
	SIZE_INPUT: 'New size in MiB',
	STATE: 'State'
} as const;

export const MOE_CACHE_STATE_LABELS: Record<MoeCacheState, string> = {
	[MoeCacheState.ACTIVE]: 'Active',
	[MoeCacheState.DISABLED]: 'Off',
	[MoeCacheState.RELEASED]: 'Released'
};
export const MOE_CACHE_SLEEPING_LABEL = 'Sleeping';

export const MOE_CACHE_NO_LOOKUPS_LABEL = 'No lookups yet';
export const MOE_CACHE_SIZE_LABEL = (configured: string, allocated: string | null): string =>
	allocated === null ? `${configured} MiB` : `${configured} MiB (${allocated} MiB allocated)`;
export const MOE_CACHE_EXPERTS_LABEL = (used: string, total: string): string =>
	`${used} of ${total}`;
export const MOE_CACHE_HIT_RATE_LABEL = (percent: string, hits: string, lookups: string): string =>
	`${percent}% (${hits} of ${lookups})`;

export const MOE_CACHE_HINTS = {
	RELEASED:
		'The cache gave its GPU memory back. The model still answers, but slower, until you restore the cache.',
	RESIZE:
		'Answers pause for a moment and the hit rate starts again. The size lasts until the model is unloaded.',
	SAVE: 'Saves which experts are in the cache, so the next start loads them first.',
	SAVE_NO_FILE: 'Start the server with --moe-cache-file to save the cache state.',
	SLEEPING: 'The server sleeps, so the cache is not in memory. A message wakes it up.'
} as const;

export const MOE_CACHE_MESSAGES = {
	READ_FAILED: (reason: string): string => `Could not read the MoE cache: ${reason}`,
	REQUEST_FAILED: (reason: string): string => `The request failed: ${reason}`,
	RESIZE_FAILED: (mib: string): string =>
		`Not resized, the size is still ${mib} MiB: the new one is too small or does not fit in the free GPU memory, or this model can only run with its cache as it is.`,
	RESIZE_RELEASED:
		'Not resized, and the old size did not fit anymore either. The cache is released.',
	RESIZE_SLEEPING: 'Not resized: the server went to sleep. Try again when it is awake.',
	RESIZED: (mib: string): string => `Resized to ${mib} MiB.`,
	RESIZED_LATER: (mib: string): string => `The cache takes ${mib} MiB when you restore it.`,
	RESTORE_FAILED: 'Not restored: the cache does not fit in the free GPU memory.',
	RESTORED: 'The cache is restored.',
	SAVE_FAILED: 'Not saved: the cache was not used yet, or the server cannot write the file.',
	SAVED: 'The cache state is saved.'
} as const;
