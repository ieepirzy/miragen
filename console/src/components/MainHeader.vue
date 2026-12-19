<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { Moon, Search, Sun } from 'lucide-vue-next'
import { setSearch, store } from '@/lib/store'
import { theme } from '@/lib/theme'

/** The header row: search in place, where the data comes from, and the theme. */
const input = ref<HTMLInputElement | null>(null)
const sources = computed(() => store.overview?.sources ?? [])
const demo = computed(() => store.overview?.mode === 'demo')

function onKey(event: KeyboardEvent) {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
    event.preventDefault()
    input.value?.focus()
  } else if (event.key === '/' && document.activeElement === document.body) {
    event.preventDefault()
    input.value?.focus()
  }
}
onMounted(() => window.addEventListener('keydown', onKey))
onBeforeUnmount(() => window.removeEventListener('keydown', onKey))
</script>

<template>
  <header class="header">
    <label class="search">
      <Search :size="16" :stroke-width="1.9" aria-hidden="true" />
      <span class="visually-hidden">Filter agents, runs and sessions</span>
      <input
        ref="input"
        type="search"
        placeholder="Filter agents and sessions"
        :value="store.search"
        autocomplete="off"
        spellcheck="false"
        @input="setSearch(($event.target as HTMLInputElement).value)"
        @keydown.esc="setSearch(''); input?.blur()"
      />
      <kbd>⌘K</kbd>
    </label>

    <div class="sources" aria-label="Sources">
      <span v-if="demo" class="pill example" title="Invented data: no miragend is being read">Example data</span>
      <span v-if="store.error" class="pill" :title="store.error"><span class="dot down" />console unreachable</span>
      <span v-for="s in sources" :key="s.id" class="pill" :title="`${s.label}: ${s.detail}`">
        <span class="dot" :class="{ ok: s.status === 'ok', down: s.status === 'down' }" />{{ s.label }}
      </span>
    </div>

    <div class="theme" role="radiogroup" aria-label="Appearance">
      <button type="button" role="radio" :aria-checked="theme === 'light'" title="Light" @click="theme = 'light'">
        <Sun :size="15" :stroke-width="1.9" aria-hidden="true" /><span>Light</span>
      </button>
      <button type="button" role="radio" :aria-checked="theme === 'dark'" title="Dark" @click="theme = 'dark'">
        <Moon :size="15" :stroke-width="1.9" aria-hidden="true" /><span>Dark</span>
      </button>
    </div>
  </header>
</template>

<style scoped>
.header { display: flex; align-items: center; gap: 14px; padding: 14px 18px 10px; }
.search {
  display: flex;
  align-items: center;
  gap: 9px;
  width: min(420px, 40%);
  height: 40px;
  padding: 0 12px 0 14px;
  border-radius: var(--radius-pill);
  background: var(--fill-control);
  box-shadow: inset 0 0 0 1px var(--glass-edge);
  color: var(--text-secondary);
}
.search:focus-within { background: var(--fill-control-hover); box-shadow: var(--focus-ring); }
.search input { flex: 1; min-width: 0; border: 0; outline: 0; background: none; color: var(--text-primary); font: var(--text-callout); }
.search input::placeholder { color: var(--text-tertiary); }
kbd { font: var(--text-caption); color: var(--text-tertiary); }
.sources { display: flex; align-items: center; gap: 6px; flex: 1; justify-content: flex-end; flex-wrap: wrap; overflow: hidden; height: 24px; }
.example { color: var(--state-attention); background: color-mix(in srgb, var(--state-attention) 16%, transparent); }
.theme { display: flex; gap: 2px; padding: 3px; border-radius: var(--radius-pill); background: var(--fill-quiet); box-shadow: inset 0 0 0 1px var(--glass-edge); }
.theme button {
  display: inline-flex; align-items: center; gap: 6px; height: 30px; padding: 0 12px;
  border-radius: var(--radius-pill); color: var(--text-secondary); font: var(--text-caption); font-size: 12px;
}
.theme button[aria-checked='true'] { background: var(--fill-selected); color: var(--text-primary); box-shadow: 0 1px 4px -1px rgb(0 0 0 / 0.2); }
@media (max-width: 1100px) { .theme span, kbd { display: none; } }
</style>
