<script setup lang="ts">
import { computed } from 'vue'
import type { PhaseSpan } from '@/lib/api'
import { PHASE_LABEL } from '@/lib/activity'

/** The run's phases as one bar, each segment as wide as its steps. */
const props = defineProps<{ phases: PhaseSpan[]; labels?: boolean }>()
const total = computed(() => props.phases.reduce((n, p) => n + p.steps, 0) || 1)
</script>

<template>
  <div class="strip" role="img" :aria-label="phases.map((p) => `${PHASE_LABEL[p.phase] ?? p.phase} ${p.steps} steps`).join(', ')">
    <div class="bar">
      <span
        v-for="(p, i) in phases"
        :key="i"
        class="seg"
        :style="{ flexGrow: p.steps, background: `var(--phase-${p.phase}, var(--text-tertiary))` }"
        :title="`${PHASE_LABEL[p.phase] ?? p.phase}: ${p.steps} steps`"
      />
      <span v-if="!phases.length" class="seg empty" />
    </div>
    <div v-if="labels" class="labels">
      <span v-for="(p, i) in phases" :key="i" :style="{ flexGrow: p.steps, flexBasis: 0 }" class="label caption">
        {{ p.steps / total > 0.1 ? PHASE_LABEL[p.phase] ?? p.phase : '' }}
      </span>
    </div>
  </div>
</template>

<style scoped>
.bar { display: flex; gap: 3px; height: 8px; }
.seg { flex-basis: 0; min-width: 6px; border-radius: 4px; transition: flex-grow calc(var(--dur-gentle) * var(--motion-scale)) var(--ease-gentle); }
.seg.empty { flex-grow: 1; background: var(--fill-quiet); }
.labels { display: flex; gap: 3px; margin-top: 6px; }
.label { overflow: hidden; white-space: nowrap; text-overflow: clip; color: var(--text-secondary); }
</style>
