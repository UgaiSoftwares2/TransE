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
  public iod : string = 'AB-04000014'

  public getJJJ() {
         if(undefined !== this.$route && this.$route.params.uId !== undefined) {
           this.iod = this.$route.params.uId
         }
         axios.get('../webapi/reaction/' + this.iod)
         .then(response => {
	       console.log(response)
               this.jjj = response.data
	       })
         .catch(function(err) {
	       console.log(err)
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
