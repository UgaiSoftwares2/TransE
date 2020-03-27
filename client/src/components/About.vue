<template>
  <div class="about">
    <h1>ID: {{ iod }}</h1>
    <H1>Profile</H1>
    <table class="table table-striped">
    <tbody>
    <tr v-for="(value, name) in jjj.profile">
    <th>{{ name }}</th><td>{{ value }}</td>
    </tr>
    </tbody>
    </table>
    <h2>DRUG</h2>
    <b-list-group>
    <b-list-group-item button v-for="item in jjj.drugs" v-bind:key="item.id">{{item}}</b-list-group-item>
    </b-list-group>
    <H1>Reaction</H1>
    <table class="table">
    <tbody>
    <tr><th>Reaction</th><td>{{jjj.reaction}}</td></tr>
    <tr><th>Tenki</th><td>{{jjj.tenki}}</td></tr>
    <tr><th>Disease</th><td>{{jjj.disease}}</td></tr>
    </tbody>
    </table>
  </div>
</template>

<script lang="ts">
import { Component, Prop, Watch, Vue } from 'vue-property-decorator'
import axios from 'axios'

@Component
export default class About extends Vue {
  result: string = ''
  public resultValue: string = this.result ;
  private count = 0

  public jjj = { profile : [] }
  public iod : string = 'AB-04000014'

  public getJJJ() {
         if(undefined !== this.$route && this.$route.params.uId !== undefined) {
	   this.iod = this.$route.params.uId
	 }
         console.log("IOD: " + this.iod)
         axios.get('http://granados.ling.flab.fujitsu.co.jp:8989/clustering/webapi/reaction/' + this.iod)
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
