<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { ArrowUpRight, Bot, Globe, Laptop } from 'lucide-vue-next'
import WidgetTile from '@/components/WidgetTile.vue'
import ApprovalCard from '@/components/ApprovalCard.vue'
import PhaseStrip from '@/components/PhaseStrip.vue'
import StepRail from '@/components/StepRail.vue'
import { api, type Agent, type RunSummary } from '@/lib/api'
import { CLASS_LABEL, PHASE_LABEL, ago, clip, statusTone } from '@/lib/activity'
import { store } from '@/lib/store'
import { useRunTail } from '@/lib/useRunTail'

/** Home: a welcome, what needs you, what is being worked on now. Not a wall of numbers. */
const router = useRouter()
const overview = computed(() => store.overview)
const query = computed(() => store.search.trim().toLowerCase())
const match = (text: string) => !query.value || text.toLowerCase().includes(query.value)

const agents = computed(() => (overview.value?.agents ?? []).filter((a) => match(`${a.name} ${a.harness ?? ''} ${a.model}`)))
const sessions = computed(() => (overview.value?.sessions ?? []).filter((s) => match(`${s.harness} ${s.cwd ?? ''} ${s.first_prompt ?? ''}`)))
const approvals = computed(() => overview.value?.approvals ?? [])
const working = computed(() => agents.value.filter((a) => a.busy))

const greeting = computed(() => {
  const h = new Date().getHours()
  return h < 5 ? 'Good night.' : h < 12 ? 'Good morning.' : h < 18 ? 'Good afternoon.' : 'Good evening.'
})
const summary = computed(() => {
  if (!overview.value) return store.error ? 'The console process is not answering.' : 'Looking around…'
  const n = approvals.value.length
  const w = working.value.length
  const needs = n === 0 ? 'Nothing needs you.' : n === 1 ? 'One thing needs you.' : `${n} things need you.`
  const busy = w === 0 ? 'No agent is mid-turn.' : w === 1 ? 'One agent is working.' : `${w} agents are working.`
  return `${needs} ${busy}`
})

// The run to show live: the first busy agent's newest running run, else its newest.
const featured = ref<{ agent: Agent; run: RunSummary } | null>(null)
const recent = ref<(RunSummary & { source: string })[]>([])

async function loadRuns() {
  const list = (overview.value?.agents ?? []).filter((a) => a.status === 'running' || a.status === 'online')
  const results = await Promise.all(
    list.map((a) =>
      api
        .runs(a.source, a.name, 5)
        .then((r) => r.runs.map((run) => ({ ...run, source: a.source, agent: a })))
        .catch(() => []),
    ),
  )
  const all = results.flat().sort((x, y) => y.started_at.localeCompare(x.started_at))
  recent.value = all.slice(0, 6)
  const live = all.find((r) => r.status === 'running') ?? all[0]
  featured.value = live ? { agent: live.agent, run: live } : null
}
watch(() => store.loadedAt, loadRuns, { immediate: true })

const target = computed(() =>
  featured.value ? { source: featured.value.agent.source, agent: featured.value.agent.name, runId: featured.value.run.run_id } : null,
)
const tail = useRunTail(target)
const current = computed(() => tail.phases.value[tail.phases.value.length - 1])
const isLive = computed(() => tail.run.value?.status === 'running')
const mix = computed(() => {
  const counts: Record<string, number> = {}
  for (const p of tail.phases.value) for (const [k, v] of Object.entries(p.counts)) counts[k] = (counts[k] ?? 0) + v
  const max = Math.max(1, ...Object.values(counts))
  return Object.entries(counts)
    .sort((a, b) => b[1] - a[1])
    .map(([cls, n]) => ({ cls, n, width: (n / max) * 100 }))
})

function openRun(source: string, agent: string, runId: string) {
  void router.push(`/tail/${source}/${agent}/${runId}`)
}
</script>

<template>
  <div class="home scroll">
    <section class="welcome">
      <h1>{{ greeting }}</h1>
      <p class="muted">{{ summary }}</p>
    </section>

    <div class="grid">
      <WidgetTile title="Now" :subtitle="featured ? `${featured.agent.name} · ${featured.run.trigger}` : 'No runs yet'" class="now">
        <template #action>
          <button v-if="featured" type="button" class="btn" @click="openRun(featured.agent.source, featured.agent.name, featured.run.run_id)">
            Open tail <ArrowUpRight :size="14" />
          </button>
        </template>
        <template v-if="featured">
          <div class="now-head">
            <span class="phase-now" :style="{ '--tone': `var(--phase-${current?.phase ?? 'explore'})` }">
              {{ current ? PHASE_LABEL[current.phase] : '—' }}
            </span>
            <span class="pill"><span class="dot" :class="isLive ? 'busy' : statusTone(tail.run.value?.status ?? '')" />{{ tail.run.value?.status ?? '…' }}</span>
            <span class="caption faint">{{ clip(featured.run.prompt_preview, 90) }}</span>
          </div>
          <PhaseStrip :phases="tail.phases.value" labels />
          <div class="now-rail scroll">
            <StepRail :events="tail.events.value" :phases="tail.phases.value" :live="isLive" compact :limit="6" />
          </div>
        </template>
        <p v-else class="empty muted">When an agent runs, its steps show here as they happen.</p>
      </WidgetTile>

      <WidgetTile title="Needs you" :subtitle="approvals.length ? 'Local approvals' : 'Nothing waiting'" class="needs">
        <template #action>
          <RouterLink v-if="approvals.length" to="/attention" class="btn">All <ArrowUpRight :size="14" /></RouterLink>
        </template>
        <div class="stack">
          <ApprovalCard v-for="a in approvals.slice(0, 2)" :key="a.request_id" :approval="a" dense />
          <p v-if="!approvals.length" class="empty muted">Approvals from your local agents appear here.</p>
        </div>
      </WidgetTile>

      <div class="agents">
        <button
          v-for="a in agents.slice(0, 6)"
          :key="a.id"
          type="button"
          class="agent mat-regular"
          :class="{ busy: a.busy }"
          @click="router.push(`/tail/${a.source}/${a.name}`)"
        >
          <span class="agent-top">
            <span class="glyph"><component :is="a.source === 'remote' ? Globe : Bot" :size="16" :stroke-width="1.8" aria-hidden="true" /></span>
            <span class="dot" :class="a.busy ? 'busy' : statusTone(a.status)" />
          </span>
          <span class="agent-name">{{ a.name }}</span>
          <span class="caption muted">{{ a.busy ? 'working' : a.status }} · {{ a.harness ?? a.source }}</span>
        </button>
      </div>

      <WidgetTile title="Recent runs" subtitle="Across every agent the console can read" class="recent">
        <ul class="list">
          <li v-for="r in recent" :key="r.run_id">
            <button type="button" class="row" @click="openRun(r.source, r.agent_name, r.run_id)">
              <span class="dot" :class="r.status === 'running' ? 'busy' : r.status === 'failed' ? 'down' : 'ok'" />
              <span class="row-main">
                <span class="row-title">{{ r.agent_name }}</span>
                <span class="caption muted">{{ clip(r.prompt_preview, 70) }}</span>
              </span>
              <span class="caption faint tabular">{{ ago(r.started_at) }}</span>
            </button>
          </li>
          <li v-if="!recent.length" class="empty muted">No runs to show yet.</li>
        </ul>
      </WidgetTile>

      <WidgetTile title="Sessions on this machine" subtitle="Claude Code, Codex and Grok started outside miragen" class="sessions">
        <ul class="list">
          <li v-for="s in sessions.slice(0, 4)" :key="s.key" class="row static">
            <Laptop :size="16" :stroke-width="1.8" class="faint" />
            <span class="row-main">
              <span class="row-title">{{ s.harness }} <span class="caption faint">{{ s.cwd }}</span></span>
              <span class="caption muted">{{ clip(s.first_prompt, 70) }}</span>
            </span>
            <span class="caption faint">{{ s.state }}</span>
          </li>
          <li v-if="!sessions.length" class="empty muted">No external sessions reported.</li>
        </ul>
      </WidgetTile>

      <WidgetTile title="Action mix" subtitle="This run, by class" class="mix">
        <div class="bars">
          <div v-for="m in mix" :key="m.cls" class="bar-row">
            <span class="caption muted">{{ CLASS_LABEL[m.cls] ?? m.cls }}</span>
            <span class="bar"><span :style="{ width: `${m.width}%` }" /></span>
            <span class="caption tabular">{{ m.n }}</span>
          </div>
          <p v-if="!tail.phases.value.length" class="empty muted">No steps yet.</p>
        </div>
      </WidgetTile>
    </div>
  </div>
</template>

<style scoped>
.home { height: 100%; padding: 6px 8px 8px; }
.welcome { padding: 12px 10px 18px; }
h1 { font: var(--text-display); letter-spacing: var(--tracking-display); }
.welcome p { margin-top: 6px; font: var(--text-body); font-size: 16px; }
.grid {
  display: grid;
  grid-template-columns: repeat(12, minmax(0, 1fr));
  grid-auto-rows: minmax(0, auto);
  gap: 14px;
}
.now { grid-column: span 6; grid-row: span 2; min-height: 400px; }
.needs { grid-column: span 3; grid-row: span 2; }
.agents { grid-column: span 3; grid-row: span 2; display: grid; grid-template-columns: 1fr 1fr; gap: 14px; align-content: start; }
.recent { grid-column: span 5; }
.sessions { grid-column: span 4; }
.mix { grid-column: span 3; }
@media (max-width: 1280px) {
  .now { grid-column: span 12; }
  .needs { grid-column: span 6; }
  .agents { grid-column: span 6; }
  .recent, .sessions { grid-column: span 6; }
  .mix { grid-column: span 12; }
}
.now-head { display: flex; align-items: center; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }
.phase-now { font: var(--text-numeral); letter-spacing: var(--tracking-display); color: var(--text-primary); position: relative; padding-left: 18px; }
.phase-now::before { content: ''; position: absolute; left: 0; top: 50%; width: 10px; height: 10px; margin-top: -5px; border-radius: 50%; background: var(--tone); }
.now-rail { margin-top: 14px; flex: 1; min-height: 0; max-height: 300px; mask-image: linear-gradient(transparent, #000 28px); padding-top: 4px; }
.stack { display: flex; flex-direction: column; gap: 10px; }
.empty { font: var(--text-callout); padding: 6px 0; }
.agent {
  display: flex; flex-direction: column; align-items: flex-start; gap: 4px; min-height: 118px; padding: 14px;
  border-radius: var(--radius-tile); text-align: left; transition: transform calc(var(--dur-snappy) * var(--motion-scale)) var(--ease-snappy);
}
.agent:hover { transform: translateY(-2px); }
.agent:active { transform: scale(0.98); }
.agent-top { display: flex; justify-content: space-between; align-items: center; width: 100%; margin-bottom: auto; }
.glyph { display: grid; place-items: center; width: 32px; height: 32px; border-radius: 50%; background: var(--fill-control); color: var(--text-secondary); }
.agent-name { font: var(--text-headline); margin-top: 18px; overflow-wrap: anywhere; }
.agent.busy { box-shadow: inset 0 0 0 1.5px color-mix(in srgb, var(--accent) 55%, transparent), 0 1px 2px rgb(0 0 0 / 0.04); }
.list { list-style: none; padding: 0; display: flex; flex-direction: column; }
.row { display: flex; align-items: center; gap: 12px; width: 100%; padding: 8px 6px; border-radius: 12px; text-align: left; }
button.row:hover { background: var(--fill-quiet); }
.row-main { flex: 1; min-width: 0; display: flex; flex-direction: column; }
.row-title { font-weight: 550; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.row-main .caption { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-weight: 400; }
.bars { display: flex; flex-direction: column; gap: 8px; }
.bar-row { display: grid; grid-template-columns: 80px 1fr 24px; align-items: center; gap: 10px; }
.bar { height: 6px; border-radius: 3px; background: var(--fill-quiet); overflow: hidden; }
.bar span { display: block; height: 100%; border-radius: 3px; background: var(--accent); transition: width calc(var(--dur-gentle) * var(--motion-scale)) var(--ease-gentle); }
</style>
