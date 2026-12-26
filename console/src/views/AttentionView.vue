<script setup lang="ts">
import { computed } from 'vue'
import ApprovalCard from '@/components/ApprovalCard.vue'
import WidgetTile from '@/components/WidgetTile.vue'
import { store } from '@/lib/store'

/** Needs you: one card per decision. Only local approvals can be answered here. */
const approvals = computed(() => store.overview?.approvals ?? [])
</script>

<template>
  <div class="attention scroll">
    <section class="welcome">
      <h1>Needs you</h1>
      <p class="muted">
        {{ approvals.length === 0 ? 'Nothing is waiting on you.' : approvals.length === 1 ? 'One decision is waiting.' : `${approvals.length} decisions are waiting.` }}
      </p>
    </section>
    <div class="cards">
      <WidgetTile v-for="a in approvals" :key="a.request_id" :title="a.agent" subtitle="Approval">
        <ApprovalCard :approval="a" />
      </WidgetTile>
      <WidgetTile title="What shows here" class="about">
        <p class="muted callout">
          Approvals your local agents queue (<span class="mono">approval_mode: queue</span>). Decisions that another control
          plane owns, such as a MiraRun intervention, are answered there, so they keep their audit trail.
        </p>
      </WidgetTile>
    </div>
  </div>
</template>

<style scoped>
.attention { height: 100%; padding: 6px 8px; }
.welcome { padding: 18px 10px 22px; }
h1 { font: var(--text-display); letter-spacing: var(--tracking-display); }
.welcome p { margin-top: 6px; font-size: 16px; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 14px; align-items: start; }
.callout { font: var(--text-callout); }
</style>
