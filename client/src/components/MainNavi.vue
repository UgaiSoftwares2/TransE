<template>
  <div class="mainNavi">
<nav class="nav nav-pills nav-fill">
<b-link class="nav-item nav-link active" href="#">Profile</b-link>
<b-link class="nav-item nav-link" href="predict.html">Prediction</b-link>
<b-link class="nav-item nav-link" href="clusters.html">Clusters</b-link>
</nav>
  </div>
</template>

<script lang="ts">
import { Component, Prop, Vue } from 'vue-property-decorator'

@Component
export default class MainNavi extends Vue {
  @Prop() public result: string = ''
  @Prop() private msg: string = 'Test Message'
}
</script>

<!-- Add "scoped" attribute to limit CSS to this component only -->
<style scoped lang="scss">
</style>
