// Guards the MoE cache panel of the model details: it shows only for a loaded model whose server
// has the endpoint and a cache, reads the counters only while someone looks, says what a change
// did even when it failed, and never makes a router load a model.

import ModelsMoeCacheLinkWrapper from './components/ModelsMoeCacheLinkWrapper.svelte';
import ModelsManagerMoeCache from '#lib/components/app/models/ModelsManager/ModelsManagerMoeCache.svelte';
import {
	MOE_CACHE_HINTS,
	MOE_CACHE_LABELS,
	MOE_CACHE_MESSAGES,
	MOE_CACHE_NO_LOOKUPS_LABEL,
	MOE_CACHE_POLL_MS,
	MOE_CACHE_TITLE
} from '#lib/constants/index.ts';
import { MoeCacheState, ServerModelStatus, ServerRole } from '#lib/enums/index.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { uiStore } from '#lib/stores/ui.svelte.ts';
import type {
	ApiLlamaCppServerProps,
	MoeCacheActionResult,
	MoeCacheInfo,
	MoeCacheStats,
	MoeCacheStatus
} from '#lib/types/index.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const MODEL = 'org/moe:Q4_K_M';
const ACTIVE: MoeCacheInfo = {
	configured_mib: 1024,
	reclaimed_mib: 0,
	state: MoeCacheState.ACTIVE
};
const RELEASED: MoeCacheInfo = {
	configured_mib: 1024,
	reclaimed_mib: 1020,
	state: MoeCacheState.RELEASED
};
const STATS: MoeCacheStats = {
	cpu_misses: 100,
	hits: 750,
	large_hits: 0,
	large_misses: 5000,
	misses: 250,
	size_mib: 1020,
	slots: 400,
	slots_used: 100,
	uploaded_mib: 300
};

interface Request {
	body: Record<string, unknown> | null;
	method: string;
	url: URL;
}

/** The requests to /moe-cache, in order. */
let requests: Request[];
let status: MoeCacheStatus;
/** What the next request answers in place of the status or the result, when it is set. */
let answer: ((request: Request) => Promise<Response> | Response) | null;
let result: MoeCacheActionResult;
let modelProps: Partial<ApiLlamaCppServerProps>;

const reads = () => requests.filter(({ method }) => method === 'GET');
const writes = () => requests.filter(({ method }) => method === 'POST');

function setTabHidden(hidden: boolean): void {
	Object.defineProperty(document, 'hidden', { configurable: true, value: hidden });
	document.dispatchEvent(new Event('visibilitychange'));
}

function setProps(props: Partial<ApiLlamaCppServerProps>): void {
	serverStore.props = props as ApiLlamaCppServerProps;
}

function resizeTo(value: string): Promise<void> {
	return userEvent.fill(page.getByLabelText(MOE_CACHE_LABELS.SIZE_INPUT), value);
}

const resizeButton = () => page.getByRole('button', { name: MOE_CACHE_LABELS.RESIZE });
const saveButton = () => page.getByRole('button', { name: MOE_CACHE_LABELS.SAVE });
const restoreButton = () => page.getByRole('button', { name: MOE_CACHE_LABELS.RESTORE });

beforeEach(() => {
	requests = [];
	answer = null;
	status = { has_file: true, is_sleeping: false, moe_cache: ACTIVE, stats: STATS };
	result = { applied: true, moe_cache: ACTIVE, ok: true };
	modelProps = { endpoint_moe_cache: true, moe_cache: ACTIVE };
	serverStore.role = ServerRole.MODEL;
	setProps({ endpoint_moe_cache: true, moe_cache: ACTIVE });

	vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
		const url = new URL(String(input), location.href);

		if (url.pathname.endsWith('/props')) return Response.json(modelProps);

		if (!url.pathname.endsWith('/moe-cache')) return new Response('{}');

		const request: Request = {
			body: init?.body ? JSON.parse(init.body as string) : null,
			method: init?.method ?? 'GET',
			url
		};

		requests.push(request);

		if (answer) return answer(request);

		return Response.json(request.method === 'POST' ? result : status);
	});
});

afterEach(() => {
	vi.useRealTimers();
	vi.unstubAllGlobals();
	Reflect.deleteProperty(document, 'hidden');
	serverStore.role = null;
	serverStore.props = null;
	modelsStore.routerModels = [];
});

describe('when the panel shows', () => {
	it.each([
		['the server does not name the endpoint', { moe_cache: ACTIVE }],
		['the endpoint is off', { endpoint_moe_cache: false, moe_cache: ACTIVE }],
		[
			'there is no cache',
			{ endpoint_moe_cache: true, moe_cache: { ...ACTIVE, state: MoeCacheState.DISABLED } }
		]
	])('stays away when %s', async (_name, props) => {
		setProps(props);
		const { container } = render(ModelsManagerMoeCache, { model: MODEL });

		await new Promise((resolve) => setTimeout(resolve, 50));

		expect(container.querySelector('section')).toBeNull();
		expect(requests).toEqual([]);
	});

	it('goes away when the server answers that it has no endpoint', async () => {
		answer = () => Response.json({ error: { message: 'not supported' } }, { status: 501 });
		const { container } = render(ModelsManagerMoeCache, { model: MODEL });

		await vi.waitFor(() => expect(requests.length).toBe(1));
		await vi.waitFor(() => expect(container.querySelector('section')).toBeNull());
	});
});

describe('the numbers', () => {
	it('shows the hit rate of the small batches and the experts', async () => {
		render(ModelsManagerMoeCache, { model: MODEL });

		await expect.element(page.getByRole('region', { name: MOE_CACHE_TITLE })).toBeVisible();
		await expect.element(page.getByText('75.0% (750 of 1,000)')).toBeVisible();
		await expect.element(page.getByText('1,024 MiB (1,020 MiB allocated)')).toBeVisible();

		const meter = page.getByRole('meter', { name: MOE_CACHE_LABELS.EXPERTS });

		await expect.element(meter).toHaveAttribute('max', '400');
		await expect.element(meter).toHaveProperty('value', 100);
	});

	it('has no hit rate before the first lookup', async () => {
		status.stats = { ...STATS, hits: 0, misses: 0 };
		render(ModelsManagerMoeCache, { model: MODEL });

		await expect.element(page.getByText(MOE_CACHE_NO_LOOKUPS_LABEL)).toBeVisible();
	});
});

describe('the polling', () => {
	beforeEach(() => {
		vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
	});

	it('reads one at a time and stops with the panel', async () => {
		let finish = () => {};

		const { unmount } = render(ModelsManagerMoeCache, { model: MODEL });

		await vi.waitFor(() => expect(reads().length).toBe(1));
		await vi.advanceTimersByTimeAsync(0);

		answer = () =>
			new Promise((resolve) => {
				finish = () => resolve(Response.json(status));
			});
		await vi.waitFor(async () => {
			await vi.advanceTimersByTimeAsync(MOE_CACHE_POLL_MS);
			expect(reads().length).toBe(2);
		});

		// a slow answer holds the next read back
		await vi.advanceTimersByTimeAsync(5 * MOE_CACHE_POLL_MS);
		expect(reads().length).toBe(2);

		finish();
		answer = null;
		await vi.waitFor(async () => {
			await vi.advanceTimersByTimeAsync(MOE_CACHE_POLL_MS);
			expect(reads().length).toBeGreaterThan(2);
		});

		const count = reads().length;

		await unmount();
		await vi.advanceTimersByTimeAsync(5 * MOE_CACHE_POLL_MS);
		expect(reads().length).toBe(count);
	});

	it('pauses while the tab is hidden', async () => {
		render(ModelsManagerMoeCache, { model: MODEL });
		await vi.waitFor(() => expect(reads().length).toBe(1));

		setTabHidden(true);
		await vi.advanceTimersByTimeAsync(5 * MOE_CACHE_POLL_MS);
		expect(reads().length).toBe(1);

		setTabHidden(false);
		await vi.waitFor(() => expect(reads().length).toBe(2));
	});

	it('stops on an error until asked again', async () => {
		answer = () => Response.json({ error: { message: 'Invalid API Key' } }, { status: 401 });
		render(ModelsManagerMoeCache, { model: MODEL });

		await expect.element(page.getByRole('alert')).toBeVisible();
		await vi.advanceTimersByTimeAsync(5 * MOE_CACHE_POLL_MS);
		expect(reads().length).toBe(1);

		answer = null;
		await page.getByRole('button', { name: MOE_CACHE_LABELS.RETRY }).click();
		await expect.element(page.getByRole('meter')).toBeVisible();
		await expect.element(page.getByRole('alert')).not.toBeInTheDocument();
	});
});

describe('the changes', () => {
	it('resizes, and only to a whole number of MiB', async () => {
		result.moe_cache = { ...ACTIVE, configured_mib: 2048 };
		render(ModelsManagerMoeCache, { model: MODEL });

		await expect.element(saveButton()).toBeEnabled();
		await expect.element(resizeButton()).toBeDisabled();

		for (const value of ['0', '-5', '1.5', '99999999999']) {
			await resizeTo(value);
			await expect.element(resizeButton()).toBeDisabled();
		}

		await userEvent.keyboard('{Enter}');
		expect(writes()).toEqual([]);

		await resizeTo('2048');
		await userEvent.keyboard('{Enter}');

		await expect
			.element(page.getByRole('status'))
			.toHaveTextContent(MOE_CACHE_MESSAGES.RESIZED('2,048'));
		expect(writes().map(({ body }) => body)).toEqual([
			{ action: 'resize', model: MODEL, size_mib: 2048 }
		]);
	});

	it.each([
		['keeps the old size', ACTIVE, true, MOE_CACHE_MESSAGES.RESIZE_FAILED('1,024')],
		['lost the cache', RELEASED, true, MOE_CACHE_MESSAGES.RESIZE_RELEASED],
		['met a sleeping server', RELEASED, false, MOE_CACHE_MESSAGES.RESIZE_SLEEPING]
	])('says so when a resize %s', async (_name, moe_cache, applied, text) => {
		result = { applied, moe_cache, ok: false };
		render(ModelsManagerMoeCache, { model: MODEL });

		await expect.element(saveButton()).toBeEnabled();
		await resizeTo('4096');
		await resizeButton().click();

		await expect.element(page.getByRole('status')).toHaveTextContent(text);
	});

	it('says so when the request fails', async () => {
		render(ModelsManagerMoeCache, { model: MODEL });

		await expect.element(saveButton()).toBeEnabled();
		answer = ({ method }) =>
			method === 'POST'
				? Response.json({ error: { message: 'broken' } }, { status: 500 })
				: Response.json(status);
		await saveButton().click();

		await expect.element(page.getByRole('status')).toHaveTextContent(/The request failed/);
		await expect.element(saveButton()).toBeEnabled();
	});

	it('runs one change at a time', async () => {
		let finish = () => {};

		render(ModelsManagerMoeCache, { model: MODEL });
		await expect.element(saveButton()).toBeEnabled();
		await resizeTo('2048');

		answer = ({ method }) =>
			method === 'POST'
				? new Promise((resolve) => {
						finish = () => resolve(Response.json(result));
					})
				: Response.json(status);
		await saveButton().click();

		await expect.element(saveButton()).toBeDisabled();
		await expect.element(resizeButton()).toBeDisabled();

		finish();
		await expect.element(page.getByRole('status')).toHaveTextContent(MOE_CACHE_MESSAGES.SAVED);
		await expect.element(resizeButton()).toBeEnabled();
	});

	it('cannot save without a file, and says why', async () => {
		status.has_file = false;
		render(ModelsManagerMoeCache, { model: MODEL });

		await expect.element(page.getByText(MOE_CACHE_HINTS.SAVE_NO_FILE)).toBeVisible();
		await expect.element(saveButton()).toBeDisabled();
	});

	it('restores only a released cache', async () => {
		render(ModelsManagerMoeCache, { model: MODEL });
		await expect.element(saveButton()).toBeEnabled();
		await expect.element(restoreButton()).not.toBeInTheDocument();
	});

	it('restores a released cache', async () => {
		status = { ...status, moe_cache: RELEASED, stats: null };
		render(ModelsManagerMoeCache, { model: MODEL });

		await expect.element(page.getByText(MOE_CACHE_HINTS.RELEASED)).toBeVisible();
		await restoreButton().click();
		await expect.element(page.getByRole('status')).toHaveTextContent(MOE_CACHE_MESSAGES.RESTORED);
		expect(writes().map(({ body }) => body)).toEqual([{ action: 'restore', model: MODEL }]);
	});

	it('forgets a success once the server sleeps', async () => {
		status = { ...status, moe_cache: RELEASED, stats: null };
		render(ModelsManagerMoeCache, { model: MODEL });

		await restoreButton().click();
		await expect.element(page.getByRole('status')).toHaveTextContent(MOE_CACHE_MESSAGES.RESTORED);

		status = { ...status, is_sleeping: true };
		await expect
			.element(page.getByText(MOE_CACHE_HINTS.SLEEPING), { timeout: 2 * MOE_CACHE_POLL_MS })
			.toBeVisible();
		await expect.element(page.getByRole('status')).toHaveTextContent(/^$/);
	});

	it('changes nothing while the server sleeps', async () => {
		status = { ...status, is_sleeping: true, moe_cache: RELEASED, stats: null };
		render(ModelsManagerMoeCache, { model: MODEL });

		await expect.element(page.getByText(MOE_CACHE_HINTS.SLEEPING)).toBeVisible();
		await expect.element(saveButton()).toBeDisabled();
		await expect.element(resizeButton()).toBeDisabled();
		await expect.element(restoreButton()).not.toBeInTheDocument();
	});
});

describe('behind a router', () => {
	const entry = (value: ServerModelStatus) => ({
		created: 0,
		id: MODEL,
		in_cache: true,
		object: 'model',
		owned_by: 'llamacpp',
		path: `/models/${MODEL}`,
		status: { value }
	});

	beforeEach(() => {
		serverStore.role = ServerRole.ROUTER;
		setProps({ role: ServerRole.ROUTER });
	});

	it('names the model and never has it loaded for a request', async () => {
		modelsStore.routerModels = [entry(ServerModelStatus.LOADED)];
		render(ModelsManagerMoeCache, { model: MODEL });

		await expect.element(saveButton()).toBeEnabled();
		await saveButton().click();
		await expect.element(page.getByRole('status')).toHaveTextContent(MOE_CACHE_MESSAGES.SAVED);

		for (const { url } of requests) expect(url.searchParams.get('autoload')).toBe('false');

		expect(reads()[0].url.searchParams.get('model')).toBe(MODEL);
		expect(reads()[0].url.searchParams.get('stats')).toBe('1');
		expect(writes()[0].body).toEqual({ action: 'save', model: MODEL });
	});

	it('starts over when the model is unloaded and loaded again', async () => {
		modelsStore.routerModels = [entry(ServerModelStatus.LOADED)];
		const { container } = render(ModelsManagerMoeCache, { model: MODEL });

		await expect.element(saveButton()).toBeEnabled();
		await saveButton().click();
		await expect.element(page.getByRole('status')).toHaveTextContent(MOE_CACHE_MESSAGES.SAVED);

		answer = () => Response.json({ error: { message: 'model is not loaded' } }, { status: 400 });
		await expect.element(page.getByRole('alert'), { timeout: 2 * MOE_CACHE_POLL_MS }).toBeVisible();
		modelsStore.routerModels = [entry(ServerModelStatus.UNLOADED)];
		await vi.waitFor(() => expect(container.querySelector('section')).toBeNull());

		const count = reads().length;

		// no answer yet, so only what the panel kept could show
		answer = () => new Promise(() => {});
		modelsStore.routerModels = [entry(ServerModelStatus.LOADED)];
		await vi.waitFor(() => expect(reads().length).toBe(count + 1));
		await expect.element(page.getByRole('region', { name: MOE_CACHE_TITLE })).toBeVisible();
		await expect.element(page.getByRole('alert')).not.toBeInTheDocument();
		await expect.element(page.getByRole('status')).toHaveTextContent(/^$/);
		await expect.element(page.getByRole('meter')).not.toBeInTheDocument();
	});

	it('comes back when the model is loaded again with the endpoint', async () => {
		modelsStore.routerModels = [entry(ServerModelStatus.LOADED)];
		answer = () => Response.json({ error: { message: 'not supported' } }, { status: 501 });
		const { container } = render(ModelsManagerMoeCache, { model: MODEL });

		await vi.waitFor(() => expect(reads().length).toBe(1));
		await vi.waitFor(() => expect(container.querySelector('section')).toBeNull());

		modelsStore.routerModels = [entry(ServerModelStatus.UNLOADED)];
		await new Promise((resolve) => setTimeout(resolve, 50));
		answer = null;
		modelsStore.routerModels = [entry(ServerModelStatus.LOADED)];
		await expect.element(page.getByRole('meter')).toBeVisible();
	});

	it('stays away from a model that is not loaded', async () => {
		modelsStore.routerModels = [entry(ServerModelStatus.UNLOADED)];
		const { container } = render(ModelsManagerMoeCache, { model: MODEL });

		await new Promise((resolve) => setTimeout(resolve, 50));

		expect(container.querySelector('section')).toBeNull();
		expect(requests).toEqual([]);
	});
});

describe('the way to the panel on a lone server', () => {
	const option = { capabilities: [], id: MODEL, model: MODEL, name: 'moe' };
	const link = () => page.getByRole('button', { name: MOE_CACHE_TITLE });

	// the link is for a desktop
	beforeEach(async () => {
		await page.viewport(1280, 900);
		setProps({ endpoint_moe_cache: true, model_path: MODEL, moe_cache: ACTIVE });
		modelsStore.models = [option];
	});

	afterEach(() => {
		uiStore.closeModelDetails();
		modelsStore.models = [];
	});

	it('opens the details of the loaded model with the keyboard', async () => {
		render(ModelsMoeCacheLinkWrapper);

		await expect.element(link()).toBeVisible();
		(link().element() as HTMLElement).focus();
		await userEvent.keyboard('{Enter}');

		const drawer = page.getByRole('dialog', { name: 'Model details' });

		await expect.element(drawer.getByRole('region', { name: MOE_CACHE_TITLE })).toBeVisible();
		await expect.element(drawer.getByText('Loaded', { exact: true })).toBeVisible();
		await expect
			.element(drawer.getByRole('button', { name: /load model/i }))
			.not.toBeInTheDocument();

		await expect.element(drawer.getByRole('button', { name: /delete/i })).not.toBeInTheDocument();

		// the drawer takes the focus, and gives it back
		await vi.waitFor(() => expect(drawer.element().contains(document.activeElement)).toBe(true));
		await userEvent.keyboard('{Escape}');
		await expect.element(link()).toHaveFocus();
	});

	it.each([
		['the endpoint is off', { endpoint_moe_cache: false, moe_cache: ACTIVE }],
		[
			'there is no cache',
			{ endpoint_moe_cache: true, moe_cache: { ...ACTIVE, state: MoeCacheState.DISABLED } }
		]
	])('has no link when %s', async (_name, props) => {
		setProps({ ...props, model_path: MODEL });
		render(ModelsMoeCacheLinkWrapper);

		await expect.element(page.getByText('moe')).toBeVisible();
		await expect.element(link()).not.toBeInTheDocument();
	});

	it('has no link beside a message', async () => {
		render(ModelsMoeCacheLinkWrapper, { useGlobalSelection: false });

		await expect.element(page.getByText('moe')).toBeVisible();
		await expect.element(link()).not.toBeInTheDocument();
	});
});
