<script setup lang="ts">
import { computed, onMounted } from 'vue'
import { useRoute } from 'vue-router'
import GlassPanel from './components/GlassPanel.vue'
import MainHeader from './components/MainHeader.vue'
import SideBar from './components/SideBar.vue'
import { startPolling } from './lib/store'
import { theme } from './lib/theme'

/** One window of thin glass over the landscape: the sidebar, then the header and the view. */
const route = useRoute()
const mode = computed(() => route.meta.mode ?? 'shell')
const wallpaper = computed(() => (theme.value === 'dark' ? '/wallpapers/dusk.svg' : '/wallpapers/aamu.svg'))
onMounted(startPolling)
</script>

<template>
  <div class="wallpaper" :style="{ backgroundImage: `url(${wallpaper})` }" aria-hidden="true" />
  <GlassPanel material="thin" radius="window" class="window">
    <SideBar />
    <main class="main" :data-mode="mode">
      <MainHeader />
      <div class="view" :class="mode">
        <RouterView v-slot="{ Component }">
          <Transition name="view" mode="out-in">
            <component :is="Component" :key="route.path.split('/')[1]" />
          </Transition>
        </RouterView>
      </div>
    </main>
  </GlassPanel>
</template>

<style scoped>
.wallpaper {
  position: fixed;
  inset: 0;
  background: var(--c-night) center / cover no-repeat;
  transition: background-image calc(var(--dur-gentle) * var(--motion-scale));
}
.window {
  position: fixed;
  inset: clamp(10px, 2.2vw, 28px);
  display: flex;
  overflow: hidden;
}
.main { flex: 1; min-width: 0; display: flex; flex-direction: column; }
.view { flex: 1; min-height: 0; padding: 4px var(--pad-window) var(--pad-window); }
.view.tool { display: flex; }
.view-enter-active, .view-leave-active { transition: opacity calc(220ms * var(--motion-scale)) var(--ease-gentle), transform calc(320ms * var(--motion-scale)) var(--ease-gentle); }
.view-enter-from { opacity: 0; transform: translateY(6px); }
.view-leave-to { opacity: 0; }
</style>
