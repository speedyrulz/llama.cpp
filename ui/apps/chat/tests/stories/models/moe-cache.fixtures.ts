import { modelServerProps } from '../chat/form/fixtures';
import { MoeCacheAction, MoeCacheState, ServerRole } from '#lib/enums/index.ts';
import { serverStore } from '#lib/stores/index.ts';
import type { MoeCacheStats, MoeCacheStatus } from '#lib/types/index.ts';

const MIB = 8192;
const STATS: MoeCacheStats = {
	cpu_misses: 0,
	hits: 184_210,
	large_hits: 5120,
	large_misses: 2048,
	misses: 21_940,
	size_mib: 8190,
	slots: 2184,
	slots_used: 1630,
	uploaded_mib: 48_200
};

/** What a server with a cache answers in each of its states. */
export const MOE_CACHE_STATUS = {
	active: {
		has_file: true,
		is_sleeping: false,
		moe_cache: { configured_mib: MIB, reclaimed_mib: 0, state: MoeCacheState.ACTIVE },
		stats: STATS
	},
	released: {
		has_file: false,
		is_sleeping: false,
		moe_cache: { configured_mib: MIB, reclaimed_mib: 8190, state: MoeCacheState.RELEASED },
		stats: null
	},
	sleeping: {
		has_file: true,
		is_sleeping: true,
		moe_cache: { configured_mib: MIB, reclaimed_mib: 8190, state: MoeCacheState.RELEASED },
		stats: null
	}
} satisfies Record<string, MoeCacheStatus>;

/**
 * Answers `/moe-cache` as a lone server that starts in this state. A resize over 16 GiB does
 * not fit. Returns what puts the page back.
 */
export function installFakeMoeCache(initial: MoeCacheStatus): () => void {
	const realFetch = window.fetch;
	const { props, role } = serverStore;

	let status = initial;

	serverStore.role = ServerRole.MODEL;
	serverStore.props = {
		...modelServerProps({}),
		endpoint_moe_cache: true,
		moe_cache: initial.moe_cache
	};

	window.fetch = async (input, init) => {
		const url = new URL(input instanceof Request ? input.url : input, window.location.href);

		if (!url.pathname.endsWith('/moe-cache')) return realFetch(input, init);

		if (init?.method !== 'POST') return Response.json(status);

		const { action, size_mib = MIB } = JSON.parse(init.body as string);
		const ok = size_mib <= 2 * MIB;

		if (ok && action !== MoeCacheAction.SAVE) {
			status = {
				...status,
				moe_cache: { configured_mib: size_mib, reclaimed_mib: 0, state: MoeCacheState.ACTIVE },
				stats: { ...STATS, hits: 0, misses: 0, size_mib }
			};
		}

		return Response.json({ applied: true, moe_cache: status.moe_cache, ok });
	};

	return () => {
		window.fetch = realFetch;
		serverStore.props = props;
		serverStore.role = role;
	};
}
