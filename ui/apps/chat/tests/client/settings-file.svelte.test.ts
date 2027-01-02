import {
	API_STORAGE_SETTINGS,
	CONFIG_LOCALSTORAGE_KEY,
	SETTING_CONFIG_DEFAULT,
	SETTINGS_FILE_PENDING_LOCALSTORAGE_KEY
} from '#lib/constants/index.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

type Settings = Record<string, unknown>;

/** A llama-server with a ui.json: `null` until it exists. Without `open` it answers 401. */
function serveFile(file: { open: boolean; settings: Settings | null }) {
	vi.stubGlobal('fetch', async (url: RequestInfo | URL, init?: RequestInit) => {
		if (!String(url).includes(API_STORAGE_SETTINGS)) return new Response('{}');

		if (!file.open) return new Response('{}', { status: 401 });

		if (init?.method === 'POST') file.settings = JSON.parse(init.body as string);

		return Response.json({ path: '/ui.json', settings: file.settings, writable: true });
	});

	return file;
}

describe('settings in ui.json', () => {
	beforeEach(() => {
		localStorage.removeItem(CONFIG_LOCALSTORAGE_KEY);
		localStorage.removeItem(SETTINGS_FILE_PENDING_LOCALSTORAGE_KEY);
		settingsStore.filePath = null;
		settingsStore.initialize();
	});

	afterEach(() => {
		settingsStore.filePath = null;
		vi.unstubAllGlobals();
	});

	it('reads the file once the API key is accepted, and keeps what it holds', async () => {
		const file = serveFile({ open: false, settings: { theme: 'dark' } });

		await settingsStore.syncWithFile();
		expect(settingsStore.filePath).toBeNull();

		settingsStore.updateConfig('apiKey', 'sk-good');
		file.open = true;
		await settingsStore.syncWithFile();

		expect(settingsStore.config.theme).toBe('dark');
		expect(settingsStore.config.apiKey).toBe('sk-good');
		expect(file.settings).toEqual({ theme: 'dark' });
	});

	it('leaves the settings with a default per browser out of the file', async () => {
		const file = serveFile({ open: true, settings: null });

		settingsStore.config.sendOnEnter = false;
		settingsStore.config.enableMcp = true;
		settingsStore.config.theme = 'dark';
		await settingsStore.syncWithFile();

		expect(file.settings).toEqual({ theme: 'dark' });
	});

	it('does not take them from the file either', async () => {
		serveFile({ open: true, settings: { enableMcp: false, sendOnEnter: false, theme: 'dark' } });

		settingsStore.config.sendOnEnter = true;
		settingsStore.config.enableMcp = true;
		await settingsStore.syncWithFile();

		expect(settingsStore.config).toMatchObject({
			enableMcp: true,
			sendOnEnter: true,
			theme: 'dark'
		});
	});

	it('takes only what the file does not hold from admin defaults that come after it', async () => {
		serveFile({ open: true, settings: { theme: 'light' } });
		Object.defineProperty(serverStore, 'props', {
			configurable: true,
			get: () => ({
				default_generation_settings: { params: {} },
				ui_settings: {
					enableMcp: !SETTING_CONFIG_DEFAULT.enableMcp,
					mcpServers: '[{"id":"admin","url":"https://example.com/mcp"}]',
					sendOnEnter: !SETTING_CONFIG_DEFAULT.sendOnEnter,
					showMessageStats: !SETTING_CONFIG_DEFAULT.showMessageStats,
					theme: 'dark'
				}
			})
		});

		await settingsStore.syncWithFile();
		settingsStore.syncWithServerDefaults();

		expect(settingsStore.config).toMatchObject({
			// the file has no say in these, so a new browser takes them from the admin
			enableMcp: !SETTING_CONFIG_DEFAULT.enableMcp,
			mcpServers: '[{"id":"admin","url":"https://example.com/mcp"}]',
			sendOnEnter: !SETTING_CONFIG_DEFAULT.sendOnEnter,
			showMessageStats: SETTING_CONFIG_DEFAULT.showMessageStats,
			theme: 'light'
		});
	});

	/** The page loaded again: the pending write is lost, localStorage is not */
	async function reload() {
		vi.clearAllTimers();
		settingsStore.filePath = null;
		settingsStore.initialize();
		await settingsStore.syncWithFile();
	}

	it.each([
		['the server was away', 1000],
		['the page reloads before the write', 100]
	])('keeps a change when %s', async (_, wait) => {
		const file = serveFile({ open: true, settings: { theme: 'light' } });

		await settingsStore.syncWithFile();
		vi.useFakeTimers();
		file.open = false;
		settingsStore.updateConfig('theme', 'dark');
		await vi.advanceTimersByTimeAsync(wait);

		file.open = true;
		// another device changes a setting with nothing pending here
		file.settings = { showMessageStats: !SETTING_CONFIG_DEFAULT.showMessageStats, theme: 'light' };
		await reload();

		const expected = {
			showMessageStats: !SETTING_CONFIG_DEFAULT.showMessageStats,
			theme: 'dark'
		};

		expect(settingsStore.config).toMatchObject(expected);
		expect(file.settings).toEqual(expected);

		// once written, the file wins again
		file.settings = { theme: 'light' };
		await reload();

		expect(settingsStore.config.theme).toBe('light');
		vi.useRealTimers();
	});

	it('writes a change that failed when the window gets focus again', async () => {
		const file = serveFile({ open: true, settings: {} });
		const warn = vi.spyOn(console, 'warn');

		await settingsStore.syncWithFile();
		file.open = false;
		settingsStore.updateConfig('theme', 'dark');
		await vi.waitFor(() => expect(warn).toHaveBeenCalled(), { timeout: 3000 });
		warn.mockRestore();

		file.open = true;
		window.dispatchEvent(new Event('focus'));
		await vi.waitFor(() => expect(file.settings).toEqual({ theme: 'dark' }));

		expect(settingsStore.config.theme).toBe('dark');
	});

	it('writes the change another tab made while the server was away', async () => {
		const changed = !SETTING_CONFIG_DEFAULT.showMessageStats;
		const file = serveFile({ open: true, settings: {} });

		await settingsStore.syncWithFile();

		// the other tab shares localStorage, not this tab's memory
		const saved = JSON.parse(localStorage.getItem(CONFIG_LOCALSTORAGE_KEY) ?? '{}');

		localStorage.setItem(
			CONFIG_LOCALSTORAGE_KEY,
			JSON.stringify({ ...saved, showMessageStats: changed })
		);
		localStorage.setItem(SETTINGS_FILE_PENDING_LOCALSTORAGE_KEY, '["showMessageStats"]');
		window.dispatchEvent(new Event('focus'));
		await vi.waitFor(() => expect(file.settings).toEqual({ showMessageStats: changed }));

		expect(settingsStore.config.showMessageStats).toBe(changed);
	});
});
