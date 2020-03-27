import Vue from 'vue'
import Router from 'vue-router'
import About from './components/About.vue'
import Prediction from './components/Prediction.vue'
import Cluster from './components/Cluster.vue'

Vue.use(Router)

export default new Router({
  routes: [
    {
      path: '/',
      name: 'About',
      component: About
    },
    {
      path: '/hello/:uId',
      name: 'Cluster',
      component: Cluster
    },
    {
      path: '/prediction/:uId',
      name: 'Prediction',
      component: Prediction
    },
    {
      path: '/about/:uId',
      name: 'About',
      component: About
    }
  ]
})
