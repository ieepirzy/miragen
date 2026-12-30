/** Follow one run: its record, its classified steps and its phases, until it ends. */
import { onScopeDispose, ref, shallowRef, watch, type Ref } from 'vue'
import { ApiError, api, type PhaseSpan, type RunDetail, type RunEvent } from './api'

export interface TailTarget {
  source: string
  agent: string
  runId: string
}

const LIVE_MS = 2000
const RETRY_MS = 6000

export function useRunTail(target: Readonly<Ref<TailTarget | null>>) {
  const events = shallowRef<RunEvent[]>([])
  const phases = shallowRef<PhaseSpan[]>([])
  const run = shallowRef<RunDetail | null>(null)
  const error = ref<string | null>(null)

  let generation = 0 // a new target makes answers for the old one stale
  let timer: number | undefined

  async function poll(t: TailTarget, mine: number, after: number): Promise<void> {
    let next = after
    let wait: number | null = LIVE_MS
    try {
      // The record first: a run seen as ended has written its last events.
      const record = await api.run(t.source, t.agent, t.runId)
      const page = await api.events(t.source, t.agent, t.runId, after)
      if (mine !== generation) return
      run.value = record
      if (page.events.length) events.value = [...events.value, ...page.events]
      phases.value = page.phases
      next = page.last_seq
      error.value = null
      if (record.finished_at) wait = null
    } catch (e) {
      if (mine !== generation) return
      error.value = e instanceof Error ? e.message : 'could not read this run'
      wait = e instanceof ApiError && e.status === 404 ? null : RETRY_MS // a run that is gone stays gone
    }
    if (wait !== null) timer = window.setTimeout(() => void poll(t, mine, next), wait)
  }

  // By value: the target is computed again on every overview, usually to the same run.
  watch(
    () => (target.value ? `${target.value.source}/${target.value.agent}/${target.value.runId}` : ''),
    () => {
      window.clearTimeout(timer)
      generation += 1
      events.value = []
      phases.value = []
      run.value = null
      error.value = null
      if (target.value) void poll(target.value, generation, 0)
    },
    { immediate: true },
  )

  onScopeDispose(() => {
    generation += 1
    window.clearTimeout(timer)
  })

  return { events, phases, run, error }
}
