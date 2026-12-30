<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ArrowDown, Lock } from 'lucide-vue-next'
import PhaseStrip from '@/components/PhaseStrip.vue'
import StepRail from '@/components/StepRail.vue'
import { api, type RunSummary } from '@/lib/api'
import { CLASS_LABEL, PHASE_LABEL, ago, clip, duration, statusTone } from '@/lib/activity'
import { store } from '@/lib/store'
import { useRunTail } from '@/lib/useRunTail'

/** Tail: pick an agent and a run, and follow its classified steps as they arrive. */
const route = useRoute()
const router = useRouter()

const query = computed(() => store.search.trim().toLowerCase())
const agents = computed(() =>
  (store.overview?.agents ?? []).filter((a) => !query.value || `${a.name} ${a.harness ?? ''}`.toLowerCase().includes(query.value)),
)
const source = computed(() => (route.params.source as string) || '')
const agentName = computed(() => (route.params.agent as string) || '')
const runId = computed(() => (route.params.run as string) || '')
const agent = computed(() => store.overview?.agents.find((a) => a.source === source.value && a.name === agentName.value) ?? null)

// With no agent chosen, open the first busy one (else the first): the tail should never be empty.
watch(
  () => [store.overview, agentName.value] as const,
  () => {
    if (agentName.value || !store.overview?.agents.length) return
    const pick = store.overview.agents.find((a) => a.busy) ?? store.overview.agents[0]
    if (pick) void router.replace(`/tail/${pick.source}/${pick.name}`)
  },
  { immediate: true },
)

const runs = ref<RunSummary[]>([])
const runsError = ref<string | null>(null)
async function loadRuns() {
  if (!agentName.value) return
  const asked = `${source.value}/${agentName.value}`
  const moved = () => asked !== `${source.value}/${agentName.value}` // another agent was picked meanwhile
  try {
    const listed = (await api.runs(source.value, agentName.value, 25)).runs
    if (moved()) return
    runs.value = listed
    runsError.value = null
    const first = runs.value[0]
    if (!runId.value && first) void router.replace(`/tail/${source.value}/${agentName.value}/${first.run_id}`)
  } catch (e) {
    if (moved()) return
    runs.value = []
    runsError.value = e instanceof Error ? e.message : 'could not list runs'
  }
}
watch(() => `${source.value}/${agentName.value}`, loadRuns, { immediate: true })
watch(() => store.loadedAt, loadRuns)

const target = computed(() => (agentName.value && runId.value ? { source: source.value, agent: agentName.value, runId: runId.value } : null))
const { events, phases, run, error } = useRunTail(target)
const live = computed(() => run.value?.status === 'running')
const counts = computed(() => {
  const c: Record<string, number> = {}
  for (const p of phases.value) for (const [k, v] of Object.entries(p.counts)) c[k] = (c[k] ?? 0) + v
  return Object.entries(c).sort((a, b) => b[1] - a[1])
})

// Follow the newest step while the reader is at the bottom; stop following once they scroll up.
const scroller = ref<HTMLElement | null>(null)
const following = ref(true)
function onScroll() {
  const el = scroller.value
  if (el) following.value = el.scrollHeight - el.scrollTop - el.clientHeight < 60
}
function toBottom() {
  const el = scroller.value
  if (el) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
}
watch(
  () => events.value.length,
  async () => {
    if (!following.value) return
    await nextTick()
    const el = scroller.value
    if (el) el.scrollTop = el.scrollHeight
  },
)
watch(runId, () => (following.value = true))
</script>

<template>
  <div class="tail">
    <aside class="pane list mat-regular">
      <div class="pane-head caption muted">Agents</div>
      <div class="scroll agents">
        <RouterLink
          v-for="a in agents"
          :key="a.id"
          :to="`/tail/${a.source}/${a.name}`"
          class="agent"
          :class="{ on: a.source === source && a.name === agentName }"
        >
          <span class="dot" :class="a.busy ? 'busy' : statusTone(a.status)" />
          <span class="agent-name">{{ a.name }}</span>
          <span class="caption faint">{{ a.source === 'remote' ? 'remote' : a.harness ?? '' }}</span>
        </RouterLink>
        <p v-if="!agents.length" class="muted empty">No agents.</p>
      </div>
      <div class="pane-head caption muted">Runs</div>
      <div class="scroll runs">
        <RouterLink
          v-for="r in runs"
          :key="r.run_id"
          :to="`/tail/${source}/${agentName}/${r.run_id}`"
          class="run"
          :class="{ on: r.run_id === runId }"
        >
          <span class="run-top">
            <span class="dot" :class="r.status === 'running' ? 'busy' : r.status === 'failed' ? 'down' : 'ok'" />
            <span class="mono faint">{{ r.run_id.slice(0, 8) }}</span>
            <span class="caption faint tabular">{{ ago(r.started_at) }}</span>
          </span>
          <span class="run-prompt">{{ clip(r.prompt_preview, 80) }}</span>
        </RouterLink>
        <p v-if="runsError" class="muted empty">{{ runsError }}</p>
        <p v-else-if="!runs.length && agentName" class="muted empty">No runs recorded.</p>
      </div>
    </aside>

    <section class="pane center mat-regular">
      <header class="center-head">
        <div class="title-row">
          <h1>{{ agentName || 'Tail' }}</h1>
          <span v-if="run" class="pill"><span class="dot" :class="live ? 'busy' : statusTone(run.status)" />{{ run.status }}</span>
          <span v-if="agent && !agent.can_act" class="pill" title="Read through miragend; the console cannot act on it"><Lock :size="11" />read-only</span>
          <span class="spacer" />
          <span v-if="run" class="caption faint">{{ run.trigger }} · {{ run.instance ?? 'ephemeral' }}</span>
        </div>
        <p v-if="run?.prompt_preview" class="prompt">{{ clip(run.prompt_preview, 220) }}</p>
        <PhaseStrip :phases="phases" labels />
      </header>
      <div ref="scroller" class="scroll rail-wrap" @scroll="onScroll">
        <p v-if="error" class="muted empty">{{ error }}</p>
        <StepRail :events="events" :phases="phases" :live="live" />
        <p v-if="!events.length && !error && target" class="muted empty">No steps yet. Model-tier runs write theirs when the turn ends.</p>
      </div>
      <button v-if="!following && live" type="button" class="btn follow" @click="toBottom"><ArrowDown :size="14" />Newest</button>
    </section>

    <aside class="pane side mat-regular scroll">
      <h2 class="caption muted">This run</h2>
      <dl v-if="run" class="facts">
        <dt>Run</dt><dd class="mono">{{ run.run_id }}</dd>
        <dt>Harness</dt><dd>{{ run.executor ?? agent?.harness ?? '—' }}</dd>
        <dt>Model</dt><dd>{{ run.model ?? agent?.model ?? '—' }}</dd>
        <dt>Started</dt><dd>{{ ago(run.started_at) }}</dd>
        <dt>Took</dt><dd class="tabular">{{ live ? 'running' : duration(run.duration_s) }}</dd>
        <dt>Tool calls</dt><dd class="tabular">{{ run.tool_call_count ?? '—' }}<span v-if="run.tool_call_failures" class="fail"> · {{ run.tool_call_failures }} failed</span></dd>
      </dl>
      <p v-if="run?.error" class="error">{{ clip(run.error, 400) }}</p>

      <h2 class="caption muted">Phases</h2>
      <ol class="phases">
        <li v-for="(p, i) in phases" :key="i">
          <span class="swatch" :style="{ background: `var(--phase-${p.phase})` }" />
          <span>{{ PHASE_LABEL[p.phase] ?? p.phase }}</span>
          <span class="caption faint tabular">{{ p.steps }}</span>
        </li>
      </ol>

      <h2 class="caption muted">By class</h2>
      <ul class="classes">
        <li v-for="[cls, n] in counts" :key="cls"><span>{{ CLASS_LABEL[cls] ?? cls }}</span><span class="tabular faint">{{ n }}</span></li>
      </ul>

      <h2 class="caption muted">Where this comes from</h2>
      <p class="callout muted">
        <template v-if="source === 'remote'">A remote agent, read through miragend's remote-agents connection. The console only reads it.</template>
        <template v-else>A local agent, read through miragend. Classes and phases are worked out here by fixed rules, with no model involved.</template>
      </p>
    </aside>
  </div>
</template>

<style scoped>
.tail { display: grid; grid-template-columns: 260px minmax(0, 1fr) 280px; gap: 12px; flex: 1; min-height: 0; }
.pane { border-radius: var(--radius-tile); min-height: 0; background: var(--tool-glass); }
.list { display: flex; flex-direction: column; padding: 8px; }
.pane-head { padding: 10px 10px 6px; text-transform: uppercase; letter-spacing: 0.07em; font-size: 10.5px; }
.agents { max-height: 38%; }
.runs { flex: 1; }
.agent, .run { display: flex; border-radius: 10px; padding: 0 10px; color: var(--text-secondary); }
.agent { align-items: center; gap: 9px; height: var(--row-height); }
.agent-name { flex: 1; min-width: 0; color: var(--text-primary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.run { flex-direction: column; gap: 3px; padding: 8px 10px; }
.run-top { display: flex; align-items: center; gap: 8px; }
.run-top .caption { margin-left: auto; }
.run-prompt { font: var(--text-callout); color: var(--text-primary); display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.agent:hover, .run:hover { background: var(--fill-quiet); }
.agent.on, .run.on { background: var(--fill-selected); box-shadow: inset 0 0 0 1px var(--glass-edge); }
.center { position: relative; display: flex; flex-direction: column; }
.center-head { padding: 16px 20px 14px; border-bottom: 1px solid var(--separator); display: flex; flex-direction: column; gap: 10px; }
.title-row { display: flex; align-items: center; gap: 10px; }
h1 { font: var(--text-title); }
.spacer { flex: 1; }
.prompt { color: var(--text-secondary); font: var(--text-callout); }
.rail-wrap { flex: 1; padding: 6px 20px 24px; }
.follow { position: absolute; bottom: 16px; left: 50%; transform: translateX(-50%); box-shadow: var(--glass-shadow); background: var(--tool-header-glass); }
.side { padding: 16px; display: flex; flex-direction: column; gap: 8px; }
.side h2 { text-transform: uppercase; letter-spacing: 0.07em; font-size: 10.5px; margin-top: 12px; }
.side h2:first-child { margin-top: 0; }
.facts { display: grid; grid-template-columns: 84px 1fr; gap: 6px 8px; font: var(--text-callout); }
.facts dt { color: var(--text-tertiary); }
.facts dd { overflow-wrap: anywhere; }
.fail, .error { color: var(--state-critical); }
.error { font: var(--text-callout); }
.phases, .classes { list-style: none; padding: 0; display: flex; flex-direction: column; gap: 6px; font: var(--text-callout); }
.phases li { display: grid; grid-template-columns: 10px 1fr auto; align-items: center; gap: 8px; }
.swatch { width: 10px; height: 10px; border-radius: 3px; }
.classes li { display: flex; justify-content: space-between; }
.callout { font: var(--text-callout); }
.empty { padding: 12px 10px; font: var(--text-callout); }
@media (max-width: 1200px) { .tail { grid-template-columns: 220px minmax(0, 1fr); } .side { display: none; } }
</style>
