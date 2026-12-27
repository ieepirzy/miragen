<script setup lang="ts">
/** A surface of one glass grade. The grade says how far it sits from the wallpaper. */
withDefaults(
  defineProps<{
    material?: 'ultrathin' | 'thin' | 'regular' | 'thick'
    as?: string
    radius?: 'window' | 'tile' | 'control' | 'pill'
  }>(),
  { material: 'regular', as: 'div', radius: 'tile' },
)
</script>

<template>
  <component :is="as" class="glass" :class="[`mat-${material}`, `radius-${radius}`]">
    <slot />
  </component>
</template>

<style scoped>
.glass { position: relative; color: var(--text-primary); }
.radius-window { border-radius: var(--radius-window); }
.radius-tile { border-radius: var(--radius-tile); }
.radius-control { border-radius: var(--radius-control); }
.radius-pill { border-radius: var(--radius-pill); }
</style>
