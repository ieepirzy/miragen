<script setup lang="ts">
import { computed, ref } from 'vue'
import { Check, X } from 'lucide-vue-next'
import { api, type Approval } from '@/lib/api'
import { ago, bareName, clip } from '@/lib/activity'
import { refresh } from '@/lib/store'

/**
 * One decision. The arguments are the agent's, so they are shown as text, cut to length,
 * with the full value one click away; nothing in them is followed or rendered as markup.
 */
const props = defineProps<{ approval: Approval; dense?: boolean }>()
const busy = ref(false)
const error = ref<string | null>(null)
const note = ref('')
const expanded = ref(false)
const name = computed(() => bareName(props.approval.tool_name))
const args = computed(() => JSON.stringify(props.approval.tool_args ?? {}, null, 2))
// What the call leaves out and the tool fills in, when the agent's harness says it.
const defaults = computed(() => {
  const given = (props.approval as Approval & { tool_defaults?: Record<string, unknown> | null }).tool_defaults
  return given && Object.keys(given).length ? JSON.stringify(given, null, 2) : null
})
const shown = computed(() => (expanded.value ? args.value : clip(args.value, 360)))

async function decide(approved: boolean) {
  busy.value = true
  error.value = null
  try {
    await api.decide(props.approval.agent, props.approval.request_id, approved, note.value.trim() || undefined)
    await refresh()
  } catch (e) {
    error.value = e instanceof Error ? e.message : 'the answer did not go through'
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <article class="card" :class="{ dense }">
    <header>
      <span class="dot attention" />
      <div class="title">
        <strong>{{ approval.agent }}</strong> wants to run <span class="mono tool">{{ name.tool }}</span>
        <span v-if="name.server" class="faint"> on {{ name.server }}</span>
      </div>
      <span class="caption faint">{{ ago(approval.created_at) }}</span>
    </header>
    <pre class="args mono">{{ shown }}</pre>
    <button v-if="args.length > 360" type="button" class="more caption" @click="expanded = !expanded">
      {{ expanded ? 'Show less' : 'Show all arguments' }}
    </button>
    <pre v-if="defaults" class="args mono">Left out, so the tool uses: {{ defaults }}</pre>
    <input v-if="!dense" v-model="note" class="note" maxlength="2000" placeholder="Add a note for the agent (optional)" />
    <footer>
      <span v-if="error" class="error caption">{{ error }}</span>
      <span v-else-if="!dense" class="caption faint">{{ approval.delivery === 'async' ? 'Runs when approved' : 'The turn is waiting' }}</span>
      <div class="actions">
        <button type="button" class="btn critical" :disabled="busy" @click="decide(false)"><X :size="15" />Deny</button>
        <button type="button" class="btn primary" :disabled="busy" @click="decide(true)"><Check :size="15" />Approve</button>
      </div>
    </footer>
  </article>
</template>

<style scoped>
.card { display: flex; flex-direction: column; gap: 10px; padding: 14px; border-radius: var(--radius-inset); background: var(--fill-quiet); box-shadow: inset 0 0 0 1px var(--glass-edge); }
header { display: flex; align-items: center; gap: 10px; }
.title { flex: 1; min-width: 0; font: var(--text-callout); }
.tool { padding: 1px 6px; border-radius: 6px; background: var(--fill-control); }
.args { margin: 0; padding: 10px 12px; border-radius: 10px; background: rgb(0 0 0 / 0.14); color: var(--text-secondary); font-size: 12px; line-height: 1.5; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 240px; overflow: auto; }
.more { align-self: flex-start; color: var(--accent); }
.note { height: 34px; padding: 0 12px; border: 0; border-radius: 10px; background: var(--fill-control); outline: none; font: var(--text-callout); }
.note:focus { box-shadow: var(--focus-ring); }
footer { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
.dense footer { justify-content: flex-end; }
.actions { display: flex; gap: 8px; }
.error { color: var(--state-critical); }
.dense .args { max-height: 96px; }
</style>
