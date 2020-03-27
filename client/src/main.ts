import Vue from 'vue'
import BootstrapVue from 'bootstrap-vue'
import App from './App.vue'
//import MainNavi from './components/MainNavi.vue'
import router from './router'

Vue.use(BootstrapVue)

import 'bootstrap/dist/css/bootstrap.css'
import 'bootstrap-vue/dist/bootstrap-vue.css'

Vue.config.productionTip = false
Vue.config.devtools = true

new Vue({
  router,
  render: h => h(App)
}).$mount('#app')
