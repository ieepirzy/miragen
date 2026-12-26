<script setup lang="ts">
import GlassPanel from './GlassPanel.vue'

/** A tile of regular glass with a quiet title row. */
defineProps<{ title: string; subtitle?: string }>()
</script>

<template>
  <GlassPanel as="section" material="regular" radius="tile" class="tile" :aria-label="title">
    <header class="head">
      <div>
        <h2>{{ title }}</h2>
        <p v-if="subtitle" class="subtitle">{{ subtitle }}</p>
      </div>
      <slot name="action" />
    </header>
    <slot />
  </GlassPanel>
</template>

<style scoped>
.tile { display: flex; flex-direction: column; padding: var(--pad-tile); min-width: 0; min-height: 0; }
.head { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; margin-bottom: 12px; }
h2 { font: var(--text-headline); }
.subtitle { font: var(--text-caption); font-weight: 400; color: var(--text-secondary); margin-top: 2px; }
</style>
