/** What every screen shares: the overview, read again every few seconds, and the filter text. */
import { computed, reactive } from 'vue'
import { api, type Overview } from './api'

const POLL_MS = 4000

export const store = reactive({
  overview: null as Overview | null,
  /** Why the console process itself did not answer; null while it does. */
  error: null as string | null,
  /** When the overview was last read: views reload their runs when it changes. */
  loadedAt: 0,
  search: '',
})

export const attentionCount = computed(() => store.overview?.approvals.length ?? 0)

export function setSearch(text: string): void {
  store.search = text
}

// Only the newest read counts: one begun before a decision must not bring its card back.
let latest = 0

export async function refresh(): Promise<void> {
  const mine = ++latest
  try {
    const overview = await api.overview()
    if (mine !== latest) return
    store.overview = overview
    store.error = null
    store.loadedAt = Date.now()
  } catch (e) {
    if (mine === latest) store.error = e instanceof Error ? e.message : 'no answer'
  }
}

let started = false

/** Read now and keep reading while the page is visible. */
export function startPolling(): void {
  if (started) return
  started = true
  const loop = async () => {
    if (!document.hidden) await refresh()
    window.setTimeout(loop, POLL_MS)
  }
  void loop()
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) void refresh()
  })
}
