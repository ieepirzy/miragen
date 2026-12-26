import { createRouter, createWebHistory } from 'vue-router'
import HomeView from './views/HomeView.vue'

declare module 'vue-router' {
  interface RouteMeta {
    mode?: 'shell' | 'tool'
    title?: string
  }
}

export const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', component: HomeView, meta: { title: 'Home' } },
    {
      path: '/tail/:source?/:agent?/:run?',
      component: () => import('./views/TailView.vue'),
      meta: { mode: 'tool', title: 'Tail' },
    },
    { path: '/attention', component: () => import('./views/AttentionView.vue'), meta: { title: 'Needs you' } },
    { path: '/fleet', component: () => import('./views/FleetView.vue'), meta: { mode: 'tool', title: 'Fleet' } },
    { path: '/settings', component: () => import('./views/SettingsView.vue'), meta: { title: 'Settings' } },
    { path: '/:pathMatch(.*)*', redirect: '/' },
  ],
})

router.afterEach((to) => {
  document.title = to.meta.title ? `${to.meta.title} · miragen console` : 'miragen console'
})
