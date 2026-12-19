<script setup lang="ts">
import { computed } from 'vue'
import WidgetTile from '@/components/WidgetTile.vue'
import { store } from '@/lib/store'
import { theme } from '@/lib/theme'

/** Settings: appearance, and where the console reads from. Sources are set where it starts. */
const sources = computed(() => store.overview?.sources ?? [])
</script>

<template>
  <div class="settings scroll">
    <section class="welcome"><h1>Settings</h1></section>
    <div class="grid">
      <WidgetTile title="Appearance" subtitle="Saved in this browser">
        <div class="choices">
          <button type="button" class="btn" :class="{ primary: theme === 'light' }" @click="theme = 'light'">Light · morning</button>
          <button type="button" class="btn" :class="{ primary: theme === 'dark' }" @click="theme = 'dark'">Dark · dusk</button>
        </div>
      </WidgetTile>
      <WidgetTile title="Sources" subtitle="Set with miragen-console's flags and environment">
        <ul class="sources">
          <li v-for="s in sources" :key="s.id">
            <span class="dot" :class="{ ok: s.status === 'ok', down: s.status === 'down' }" />
            <span class="name">{{ s.label }}</span>
            <span class="muted caption">{{ s.detail }}</span>
          </li>
        </ul>
      </WidgetTile>
      <WidgetTile title="How this console keeps to itself">
        <ul class="notes muted">
          <li>It listens on loopback only and answers only to its own host name, so other sites cannot reach it through your browser.</li>
          <li>Anything that changes state needs this page's own origin and a token that only this page can read.</li>
          <li>Text from agents is shown as text and cut to length, so a run cannot put markup or script on this page.</li>
          <li>Remote agents and external sessions are read-only here.</li>
        </ul>
      </WidgetTile>
    </div>
  </div>
</template>

<style scoped>
.settings { height: 100%; padding: 6px 8px; }
.welcome { padding: 18px 10px 22px; }
h1 { font: var(--text-display); letter-spacing: var(--tracking-display); }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 14px; align-items: start; }
.choices { display: flex; gap: 8px; }
.sources, .notes { list-style: none; padding: 0; display: flex; flex-direction: column; gap: 10px; font: var(--text-callout); }
.sources li { display: flex; align-items: center; gap: 10px; }
.name { flex: 1; }
</style>
