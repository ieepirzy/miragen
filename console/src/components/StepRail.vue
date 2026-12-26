<script setup lang="ts">
import { computed } from 'vue'
import type { PhaseSpan, RunEvent } from '@/lib/api'
import { CLASS_LABEL, PHASE_LABEL, answerOf, toStep, type Step } from '@/lib/activity'

/**
 * The tail: a vertical rail of classified steps grouped into phases. Each step has an icon
 * node, its class, a headline, the one argument that says what it touched, and quieter detail.
 * Everything shown is text from the run: rendered as text, cut to length.
 */
const props = defineProps<{ events: RunEvent[]; phases: PhaseSpan[]; live?: boolean; compact?: boolean; limit?: number }>()

interface Group {
  phase: string
  first: number
  steps: Step[]
  answers: Map<number, string>
}

const groups = computed<Group[]>(() => {
  const steps: Step[] = []
  const answers = new Map<number, string>()
  let lastAsk = -1
  for (const event of props.events) {
    const step = toStep(event)
    if (step) {
      steps.push(step)
      if (step.cls === 'ask') lastAsk = step.seq
    } else {
      const answer = answerOf(event)
      if (answer && lastAsk >= 0) answers.set(lastAsk, answer)
    }
  }
  const shown = props.limit ? steps.slice(-props.limit) : steps
  const out: Group[] = []
  for (const step of shown) {
    const span = props.phases.find((p) => step.seq >= p.first_seq && step.seq <= p.last_seq)
    const phase = span?.phase ?? 'explore'
    const last = out[out.length - 1]
    if (last && last.phase === phase && last.first === (span?.first_seq ?? -1)) last.steps.push(step)
    else out.push({ phase, first: span?.first_seq ?? -1, steps: [step], answers })
  }
  return out
})
</script>

<template>
  <ol class="rail" :class="{ compact }">
    <li v-for="(g, gi) in groups" :key="gi" class="group">
      <div class="phase" :style="{ '--tone': `var(--phase-${g.phase})` }">
        <span class="phase-dot" />
        <span class="phase-name">{{ PHASE_LABEL[g.phase] ?? g.phase }}</span>
        <span class="phase-count caption tabular">{{ g.steps.length }} {{ g.steps.length === 1 ? 'step' : 'steps' }}</span>
      </div>
      <ol>
        <li v-for="s in g.steps" :key="s.seq" class="step" :class="[`c-${s.cls}`, { failed: s.failed }]">
          <span class="node" :style="{ '--tone': `var(--phase-${g.phase})` }">
            <component :is="s.icon" :size="compact ? 14 : 16" :stroke-width="1.8" aria-hidden="true" />
          </span>
          <div class="content">
            <div class="line">
              <span class="cls caption">{{ CLASS_LABEL[s.cls] ?? s.cls }}</span>
              <span class="headline">{{ s.headline }}</span>
              <span v-if="s.server" class="server caption">{{ s.server }}</span>
              <span v-if="s.failed" class="fail caption">failed</span>
            </div>
            <p v-if="s.subject" class="subject mono">{{ s.subject }}</p>
            <p v-if="s.body && !compact" class="body" :class="{ message: s.cls === 'message' }">{{ s.body }}</p>
            <p v-if="g.answers.get(s.seq)" class="answer caption">Answered: {{ g.answers.get(s.seq) }}</p>
          </div>
        </li>
      </ol>
    </li>
    <li v-if="live" class="live">
      <span class="node pulse"><span class="dot busy" /></span>
      <span class="muted">Working…</span>
    </li>
  </ol>
</template>

<style scoped>
.rail { list-style: none; padding: 0; display: flex; flex-direction: column; gap: 4px; }
.rail ol { list-style: none; padding: 0; position: relative; }
.rail ol::before { content: ''; position: absolute; left: 19px; top: 4px; bottom: 4px; width: 1.5px; background: var(--separator); }
.phase {
  position: sticky; top: 4px; z-index: 2; display: flex; align-items: center; gap: 8px; width: fit-content;
  margin: 8px 0 4px 6px; padding: 5px 12px 5px 7px; border-radius: var(--radius-pill);
  background: var(--tool-header-glass); backdrop-filter: blur(12px); box-shadow: inset 0 0 0 1px var(--glass-edge);
}
.phase-dot { width: 14px; height: 14px; border-radius: 50%; background: color-mix(in srgb, var(--tone) 35%, transparent); box-shadow: inset 0 0 0 3px var(--tone); }
.phase-name { font: var(--text-headline); }
.phase-count { color: var(--text-tertiary); }
.step { position: relative; display: flex; gap: 12px; padding: 5px 0; }
.node {
  position: relative; z-index: 1; flex: none; display: grid; place-items: center;
  width: 40px; height: 40px; border-radius: 50%;
  background: rgb(var(--glass-base) / 0.9);
  box-shadow: inset 0 0 0 1.5px color-mix(in srgb, var(--tone) 55%, var(--separator)), 0 1px 3px rgb(0 0 0 / 0.12);
  color: var(--text-primary);
}
.failed .node { box-shadow: inset 0 0 0 1.5px var(--state-critical); color: var(--state-critical); }
.c-ask .node { box-shadow: inset 0 0 0 1.5px var(--state-attention); color: var(--state-attention); }
.content { min-width: 0; flex: 1; padding-top: 3px; }
.line { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
.cls { color: var(--text-tertiary); text-transform: uppercase; letter-spacing: 0.06em; font-size: 10.5px; min-width: 86px; }
.headline { font-weight: 560; overflow-wrap: anywhere; }
.server { color: var(--text-tertiary); padding: 0 6px; border-radius: 6px; background: var(--fill-quiet); }
.fail { color: var(--state-critical); }
.subject { margin-top: 3px; padding: 5px 9px; border-radius: 8px; background: var(--fill-quiet); color: var(--text-secondary); white-space: pre-wrap; overflow-wrap: anywhere; display: inline-block; max-width: 100%; }
.body { margin-top: 3px; color: var(--text-secondary); font: var(--text-callout); overflow-wrap: anywhere; }
.body.message { color: var(--text-primary); font: var(--text-body); max-width: 72ch; }
.answer { margin-top: 4px; color: var(--state-positive); }
.live { display: flex; align-items: center; gap: 12px; padding: 6px 0; }
.compact .node { width: 30px; height: 30px; }
.compact ol::before { left: 14.5px; }
.compact .phase { margin-left: 1px; }
.compact .cls { min-width: 0; }
.compact .subject { padding: 2px 7px; font-size: 11.5px; }
</style>
