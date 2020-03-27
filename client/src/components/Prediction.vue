<template>
  <div class="prediction">
    <h1>AA: {{ $route.params.uId }}</h1>
    <H1>Reaction</H1>
    <table class="table table-striped">
    <tbody>
    <tr v-for="(value, name) in jjj.preaction">
    <th>{{ name }}</th><td>{{ value }}</td>
    </tr>
    </tbody>
    </table>
    <h2>Tenki</h2>
    <table class="table table-striped">
    <thead><th>Tenki</th><th>Score</th></thead>
    <tbody>
    <tr v-for="(value, name) in jjj.ptenki">
    <th>{{ name }}</th><td>{{ value }}</td>
    </tr>
    </tbody>
    </table>
  </div>
</template>

<script lang="ts">
import { Component, Prop, Watch, Vue } from 'vue-property-decorator'
import axios from 'axios'

@Component
export default class Prediction extends Vue {
  result: string = ''
  public resultValue: string = this.result ;
  private count = 0

  public jjj = { profile : [] }

  public getJJJ() {
         axios.get('http://granados.ling.flab.fujitsu.co.jp:8989/clustering/webapi/reaction/AB-04000014')
         .then(response => {
	       console.log(response)
               this.jjj = response.data
//	       return response
	       })
         .catch(function(err) {
	       console.log(err)
//	       return {}
	       } )

  }

  created() {
     console.log("Created About")
     this.getJJJ()
  }

  updated() {
     console.log("Updated About")
  }
}
</script>

<!-- Add "scoped" attribute to limit CSS to this component only -->
<style scoped lang="scss">
</style>
