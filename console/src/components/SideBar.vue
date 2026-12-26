<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { Activity, Bell, House, Server, Settings } from 'lucide-vue-next'
import type { Component } from 'vue'
import { attentionCount } from '@/lib/store'

/** The sidebar: compact, full height, joined to the window. The selection tile slides. */
interface Item {
  to: string
  label: string
  icon: Component
  match: (p: string) => boolean
  badge?: number
}

const places = computed<Item[]>(() => [
  { to: '/', label: 'Home', icon: House, match: (p) => p === '/' },
  { to: '/tail', label: 'Tail', icon: Activity, match: (p) => p.startsWith('/tail') },
  { to: '/attention', label: 'Needs you', icon: Bell, match: (p) => p.startsWith('/attention'), badge: attentionCount.value },
  { to: '/fleet', label: 'Fleet', icon: Server, match: (p) => p.startsWith('/fleet') },
])
const foot = computed<Item[]>(() => [
  { to: '/settings', label: 'Settings', icon: Settings, match: (p) => p.startsWith('/settings') },
])
const all = computed(() => [...places.value, ...foot.value])

const route = useRoute()
const router = useRouter()
const links = ref<HTMLElement[]>([])
const indicatorY = ref<number | null>(null)

async function place() {
  await nextTick()
  const el = links.value[all.value.findIndex((i) => i.match(route.path))]
  indicatorY.value = el ? el.offsetTop : null
}
watch(() => route.path, place)
onMounted(() => {
  void place()
  window.addEventListener('resize', place)
})
onBeforeUnmount(() => window.removeEventListener('resize', place))
</script>

<template>
  <nav class="sidebar" aria-label="Places">
    <RouterLink to="/" class="mark" title="miragen console" aria-label="miragen console, home">
      <svg viewBox="0 0 32 32" aria-hidden="true"><path d="M8 21V11l8 7 8-7v10" /></svg>
    </RouterLink>
    <span v-if="indicatorY !== null" class="indicator" :style="{ transform: `translateY(${indicatorY}px)` }" aria-hidden="true" />
    <div class="places">
      <a
        v-for="(item, i) in places"
        :key="item.to"
        :ref="(el) => (links[i] = el as HTMLElement)"
        :href="item.to"
        class="item"
        :aria-current="item.match(route.path) ? 'page' : undefined"
        :title="item.label"
        @click.prevent="router.push(item.to)"
      >
        <component :is="item.icon" :size="20" :stroke-width="1.75" aria-hidden="true" />
        <span class="visually-hidden">{{ item.label }}</span>
        <span v-if="item.badge" class="badge tabular" :aria-label="`${item.badge} waiting`">{{ item.badge }}</span>
      </a>
    </div>
    <a
      v-for="(item, i) in foot"
      :key="item.to"
      :ref="(el) => (links[places.length + i] = el as HTMLElement)"
      :href="item.to"
      class="item"
      :aria-current="item.match(route.path) ? 'page' : undefined"
      :title="item.label"
      @click.prevent="router.push(item.to)"
    >
      <component :is="item.icon" :size="20" :stroke-width="1.75" aria-hidden="true" />
      <span class="visually-hidden">{{ item.label }}</span>
    </a>
  </nav>
</template>

<style scoped>
.sidebar {
  --item: 44px;
  position: relative;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  width: var(--sidebar-width);
  padding: 16px 0;
  border-right: 1px solid var(--separator);
}
.mark {
  display: grid;
  place-items: center;
  width: var(--item);
  height: var(--item);
  margin-bottom: 18px;
  border-radius: 14px;
  background: var(--text-primary);
}
.mark svg { width: 22px; height: 22px; fill: none; stroke: rgb(var(--glass-base)); stroke-width: 2.4; stroke-linecap: round; stroke-linejoin: round; }
.places { display: flex; flex-direction: column; gap: 6px; flex: 1; }
.item {
  position: relative;
  z-index: 1;
  display: grid;
  place-items: center;
  width: var(--item);
  height: var(--item);
  border-radius: 14px;
  color: var(--text-secondary);
  transition: color var(--dur-fade), background var(--dur-fade);
}
.item:hover { color: var(--text-primary); background: var(--fill-quiet); }
.item[aria-current='page'] { color: var(--text-primary); background: none; }
.indicator {
  position: absolute;
  top: 0;
  left: calc(50% - var(--item) / 2);
  width: var(--item);
  height: var(--item);
  border-radius: 14px;
  background: var(--fill-selected);
  box-shadow: inset 0 0 0 1px var(--glass-edge), 0 2px 8px -2px rgb(0 0 0 / 0.12);
  transition: transform calc(var(--dur-gentle) * var(--motion-scale)) var(--ease-gentle);
}
.badge {
  position: absolute;
  top: 3px;
  right: 2px;
  min-width: 17px;
  height: 17px;
  padding: 0 5px;
  border-radius: 9px;
  background: var(--state-attention);
  color: #1a1206;
  font: 600 10.5px/17px var(--font-sans);
  text-align: center;
}
</style>
