import type { MoeCacheState } from '#lib/enums/index.ts';

/** The `moe_cache` object of `/props` and `/moe-cache` */
export interface MoeCacheInfo {
	configured_mib: number;
	reclaimed_mib: number;
	state: MoeCacheState;
}

/** Counters since the cache was allocated, a resize or a restore sets them back to zero */
export interface MoeCacheStats {
	/** Part of `misses`, computed on the CPU */
	cpu_misses: number;
	/** Lookups of small batches, which is what generating text runs */
	hits: number;
	large_hits: number;
	large_misses: number;
	misses: number;
	size_mib: number;
	/** How many experts the cache has room for */
	slots: number;
	slots_used: number;
	uploaded_mib: number;
}

/** What `GET /moe-cache?stats=1` answers */
export interface MoeCacheStatus {
	/** Whether the server has a `--moe-cache-file` to save to */
	has_file: boolean;
	is_sleeping: boolean;
	moe_cache: MoeCacheInfo;
	/** Null while the cache is not in memory */
	stats: MoeCacheStats | null;
}

/** What `POST /moe-cache` answers; a change that failed is still an HTTP 200, with `ok: false` */
export interface MoeCacheActionResult {
	applied: boolean;
	moe_cache: MoeCacheInfo;
	ok: boolean;
}
