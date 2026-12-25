/**
 * MoeCacheService - Reads and changes the MoE cache of a model, through /moe-cache
 *
 * Stateless; the MoE cache panel polls it while it is on screen. The server has the endpoint
 * only with `--endpoint-moe-cache`, which `/props` reports as `endpoint_moe_cache`.
 *
 * A router needs the model's name, a lone server ignores it. `autoload=false` keeps the router
 * from loading a model for a request.
 */

import { API_MOE_CACHE } from '#lib/constants/index.ts';
import type { MoeCacheAction } from '#lib/enums/index.ts';
import type { MoeCacheActionResult, MoeCacheStatus } from '#lib/types/index.ts';
import { apiFetchWithParams, apiPost } from '#lib/utils/index.ts';

export class MoeCacheService {
	/** The state with the counters. It neither wakes up a sleeping server nor keeps one awake. */
	static getStatus(model: string): Promise<MoeCacheStatus> {
		return apiFetchWithParams<MoeCacheStatus>(
			API_MOE_CACHE,
			{ autoload: 'false', model, stats: '1' },
			{ authOnly: true }
		);
	}

	/**
	 * @param sizeMib - The new size, for a resize
	 * @returns What the server did: check `ok`, a change that failed does not throw
	 */
	static run(
		model: string,
		action: MoeCacheAction,
		sizeMib?: number
	): Promise<MoeCacheActionResult> {
		return apiPost<MoeCacheActionResult>(`${API_MOE_CACHE}?autoload=false`, {
			action,
			model,
			...(sizeMib === undefined ? {} : { size_mib: sizeMib })
		});
	}
}
