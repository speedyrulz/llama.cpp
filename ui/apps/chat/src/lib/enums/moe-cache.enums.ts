/**
 * What `/moe-cache` reports of the cache for the experts of a MoE model
 */
export enum MoeCacheState {
	/** In device memory and in use */
	ACTIVE = 'active',
	/** The server runs without one */
	DISABLED = 'disabled',
	/** Its device memory is freed, the model runs on without it */
	RELEASED = 'released'
}

/**
 * What the app asks of `POST /moe-cache`
 */
export enum MoeCacheAction {
	RESIZE = 'resize',
	RESTORE = 'restore',
	SAVE = 'save'
}
