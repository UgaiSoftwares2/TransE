<template>
  <div class="cluster">
    <h1>Cluster: {{ $route.params.uId }}</h1>
    <div class="card border rounded border-primary mb-3" v-for="cluster in jjj.cluster">
    <div class="card-header text-white bg-primary"><H2>Cluster</H2></div>
    <div class="card-body">
    <table class="table">
    <tbody>
    <tr v-for="(value, name) in cluster.profile">
    <th>{{ name }}</th><td>{{value}}</td>
    </tr>
    </tbody>
    </table>
    <H2>DRUGS</H2>
    <b-list-group>
    <b-list-group-item v-for="item in cluster.drugs" v-bind:key="item.id">{{item}}</b-list-group-item>
    </b-list-group>
    </div>
    </div>
  </div>
</template>

<script lang="ts">
import { Component, Prop, Watch, Vue } from 'vue-property-decorator'
import axios from 'axios'

@Component
export default class Cluster extends Vue {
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
