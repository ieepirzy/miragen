<script setup lang="ts">
import { computed } from 'vue'
import { useRouter } from 'vue-router'
import { Lock } from 'lucide-vue-next'
import { ago, clip, statusTone } from '@/lib/activity'
import { store } from '@/lib/store'

/** Fleet: every agent and session the console can see, which source it came from, and what may be done with it. */
const router = useRouter()
const query = computed(() => store.search.trim().toLowerCase())
const has = (s: string) => !query.value || s.toLowerCase().includes(query.value)
const agents = computed(() => (store.overview?.agents ?? []).filter((a) => has(`${a.name} ${a.harness ?? ''} ${a.model} ${a.source}`)))
const sessions = computed(() => (store.overview?.sessions ?? []).filter((s) => has(`${s.harness} ${s.cwd ?? ''} ${s.first_prompt ?? ''}`)))
</script>

<template>
  <div class="fleet mat-regular">
    <div class="scroll table-wrap">
      <table>
        <thead>
          <tr>
            <th>Name</th>
            <th>Source</th>
            <th>Status</th>
            <th>Harness</th>
            <th>Model</th>
            <th>Mode</th>
            <th>Can act</th>
            <th />
          </tr>
        </thead>
        <tbody>
          <tr v-for="a in agents" :key="a.id" @click="router.push(`/tail/${a.source}/${a.name}`)">
            <td><span class="name"><span class="dot" :class="a.busy ? 'busy' : statusTone(a.status)" />{{ a.name }}</span></td>
            <td>{{ a.source === 'local' ? 'miragend (local)' : 'remote via miragend' }}</td>
            <td>{{ a.busy ? 'working' : a.status }}</td>
            <td>{{ a.harness ?? '—' }}</td>
            <td class="mono faint">{{ a.model || '—' }}</td>
            <td>{{ a.mode || '—' }}</td>
            <td><span v-if="a.can_act">yes</span><span v-else class="faint"><Lock :size="11" /> read-only</span></td>
            <td class="open">Tail ›</td>
          </tr>
          <tr class="section"><td colspan="8">External sessions</td></tr>
          <tr v-for="s in sessions" :key="s.key" class="static">
            <td><span class="name"><span class="dot" :class="statusTone(s.state)" />{{ s.harness }}</span></td>
            <td>sessions plane</td>
            <td>{{ s.state }}</td>
            <td>{{ s.harness }}</td>
            <td class="faint mono">{{ clip(s.cwd, 40) }}</td>
            <td class="faint">{{ clip(s.first_prompt, 48) }}</td>
            <td class="faint"><Lock :size="11" /> read-only</td>
            <td class="faint tabular">{{ ago(s.last_seen_at) }}</td>
          </tr>
          <tr v-if="!sessions.length" class="static"><td colspan="8" class="faint">No external sessions reported.</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</template>

<style scoped>
.fleet { flex: 1; min-height: 0; border-radius: var(--radius-tile); background: var(--tool-glass); overflow: hidden; display: flex; }
.table-wrap { flex: 1; }
table { width: 100%; border-collapse: collapse; font: var(--text-body); }
th {
  position: sticky; top: 0; z-index: 1; height: 38px; padding: 0 14px; text-align: left;
  font: var(--text-caption); color: var(--text-secondary); background: var(--tool-header-glass);
  backdrop-filter: blur(12px); border-bottom: 1px solid var(--separator);
}
td { height: var(--row-height); padding: 0 14px; border-bottom: 1px solid var(--separator); white-space: nowrap; }
tbody tr:not(.static):not(.section) { cursor: pointer; }
tbody tr:not(.static):not(.section):hover { background: var(--fill-quiet); }
.name { display: inline-flex; align-items: center; gap: 9px; font-weight: 550; }
.open { color: var(--text-tertiary); text-align: right; }
.section td { height: 30px; font: var(--text-caption); color: var(--text-tertiary); text-transform: uppercase; letter-spacing: 0.07em; padding-top: 10px; }
.faint svg { vertical-align: -1px; }
</style>
